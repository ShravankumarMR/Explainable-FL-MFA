from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from app.agents.biometric.mouse_authentication.bilstm_cnn_model import MouseAuthenticationModel
from app.agents.biometric.mouse_authentication.bilstm_cnn_trainer import MouseAuthenticationTrainer
from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationModelConfig,
    MouseAuthenticationTrainingConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.data import create_mouse_authentication_dataloaders
from app.agents.biometric.mouse_authentication.local_client import BilstmLocalClient, SiameseLocalClient
from app.agents.biometric.mouse_authentication.paths import resolve_bank_paths
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import (
    SiameseDataBundle,
    SiameseTCNTrainer,
    create_siamese_dataloaders,
)
from app.agents.federated_learning.biometric.security import inject_label_noise

StateDict = dict[str, torch.Tensor]


class FocalBinaryWithLogitsLoss(nn.Module):
    def __init__(self, *, pos_weight: float, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight), dtype=torch.float32))

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        base = nn.functional.binary_cross_entropy_with_logits(
            logits,
            labels,
            pos_weight=self.pos_weight.to(logits.device),
            reduction="none",
        )
        probabilities = torch.sigmoid(logits)
        pt = labels * probabilities + (1.0 - labels) * (1.0 - probabilities)
        focal_factor = (1.0 - pt).pow(self.gamma)
        return (base * focal_factor).mean()


class PairWeightedCosineEmbeddingLoss(nn.Module):
    def __init__(self, *, pos_weight: float, margin: float = 0.2, gamma: float = 0.0) -> None:
        super().__init__()
        self.base = nn.CosineEmbeddingLoss(margin=margin, reduction="none")
        self.pos_weight = float(pos_weight)
        self.gamma = float(gamma)

    def forward(self, emb_a: torch.Tensor, emb_b: torch.Tensor, pair_labels: torch.Tensor) -> torch.Tensor:
        losses = self.base(emb_a, emb_b, pair_labels)
        similarities = ((emb_a * emb_b).sum(dim=-1) + 1.0) / 2.0
        positive_mask = pair_labels > 0
        negative_mask = ~positive_mask
        weights = torch.ones_like(losses)
        if positive_mask.any():
            weights = weights + positive_mask.float() * max(self.pos_weight - 1.0, 0.0)
        if self.gamma > 0.0:
            focal_term = torch.ones_like(losses)
            focal_term = torch.where(positive_mask, (1.0 - similarities).pow(self.gamma), focal_term)
            focal_term = torch.where(negative_mask, similarities.pow(self.gamma), focal_term)
            weights = weights * focal_term
        return (losses * weights).mean()


@dataclass
class ClientUpdate:
    bank_name: str
    weights: StateDict
    sample_count: int
    validation_metrics: dict[str, float]
    thresholds: dict[str, float]
    reference_embedding: np.ndarray | None = None
    local_model_weights: StateDict | None = None
    train_size: int = 0
    validation_size: int = 0
    test_size: int = 0
    training_diagnostics: dict[str, Any] | None = None


class FederatedBiometricClient:
    def __init__(
        self,
        *,
        bank_name: str,
        target_user_id: str,
        model_type: str,
        feature_config: MouseSequenceFeatureConfig,
        bilstm_config: MouseAuthenticationModelConfig,
        siamese_config: SiameseTCNModelConfig,
        training_config: MouseAuthenticationTrainingConfig,
        project_root: Path,
        fl_loss: str = "weighted_bce",
    ) -> None:
        normalized_bank = bank_name.strip().lower()
        if normalized_bank not in {"bank_a", "bank_b"}:
            raise ValueError("bank_name must be bank_a or bank_b")

        self.bank_name = normalized_bank
        self.target_user_id = target_user_id
        self.model_type = model_type.strip().lower()
        self.feature_config = feature_config
        self.bilstm_config = bilstm_config
        self.siamese_config = siamese_config
        self.training_config = training_config
        self.project_root = project_root
        self.fl_loss = fl_loss.strip().lower()

        self.bank_paths = resolve_bank_paths(bank_name=self.bank_name, project_root=self.project_root)
        self.events_path = self.bank_paths.events_path

    def _configure_fl_loss(self, *, trainer: Any, data_bundle: Any) -> None:
        if self.model_type == "bilstm_cnn":
            labels = data_bundle.train_loader.dataset._labels.detach().cpu().numpy().astype(np.float32)
            positives = float(np.sum(labels == 1.0))
            negatives = float(np.sum(labels == 0.0))
            pos_weight = max(negatives / max(positives, 1.0), 1.0)
            device = next(trainer.model.parameters()).device
            if self.fl_loss == "focal":
                trainer._criterion = FocalBinaryWithLogitsLoss(pos_weight=pos_weight, gamma=2.0).to(device)
            else:
                trainer._criterion = nn.BCEWithLogitsLoss(
                    pos_weight=torch.tensor(pos_weight, dtype=torch.float32, device=device)
                )
            return

        pair_labels = np.asarray(data_bundle.pair_train_loader.dataset._pair_labels, dtype=np.float32)
        positives = float(np.sum(pair_labels == 1.0))
        negatives = float(np.sum(pair_labels == -1.0))
        pos_weight = max(negatives / max(positives, 1.0), 1.0)
        gamma = 2.0 if self.fl_loss == "focal" else 0.0
        trainer._criterion = PairWeightedCosineEmbeddingLoss(
            pos_weight=pos_weight, margin=self.siamese_config.contrastive_margin, gamma=gamma
        )

    def personalize_head_only(
        self,
        global_model_weights: StateDict,
        *,
        round_seed: int,
        local_epochs: int,
    ) -> StateDict:
        model = self._initialize_model()
        model.load_state_dict(global_model_weights, strict=True)
        for name, param in model.named_parameters():
            if self.model_type == "bilstm_cnn":
                param.requires_grad = name.startswith("_classifier")
            else:
                param.requires_grad = name.startswith("_encoder._projection")

        local_config = MouseAuthenticationTrainingConfig(
            batch_size=self.training_config.batch_size,
            learning_rate=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
            epochs=local_epochs,
            early_stopping_patience=self.training_config.early_stopping_patience,
            early_stopping_min_delta=self.training_config.early_stopping_min_delta,
            validation_fraction=self.training_config.validation_fraction,
            heldout_validation_fraction=self.training_config.heldout_validation_fraction,
            random_seed=round_seed,
            decision_threshold=self.training_config.decision_threshold,
            device=self.training_config.device,
        )
        data_bundle = self._build_data_bundle(
            random_seed=round_seed,
            split_seed=(
                self.training_config.random_seed
                if self.training_config.split_seed is None
                else self.training_config.split_seed
            ),
        )
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        if not trainable:
            return {key: value.detach().clone() for key, value in model.state_dict().items()}

        if self.model_type == "bilstm_cnn":
            trainer = MouseAuthenticationTrainer(model=model, config=local_config)
            self._configure_fl_loss(trainer=trainer, data_bundle=data_bundle)
            trainer._optimizer = torch.optim.Adam(
                trainable,
                lr=local_config.learning_rate,
                weight_decay=local_config.weight_decay,
            )
            BilstmLocalClient.local_train(
                trainer=trainer,
                train_loader=data_bundle.train_loader,
                validation_loader=data_bundle.validation_loader,
            )
            return {key: value.detach().clone() for key, value in trainer.model.state_dict().items()}

        trainer = SiameseTCNTrainer(model=model, config=local_config)
        self._configure_fl_loss(trainer=trainer, data_bundle=data_bundle)
        trainer._optimizer = torch.optim.Adam(
            trainable,
            lr=local_config.learning_rate,
            weight_decay=local_config.weight_decay,
        )
        SiameseLocalClient.local_train(trainer=trainer, bundle=data_bundle)
        return {key: value.detach().clone() for key, value in trainer.model.state_dict().items()}

    def _initialize_model(self) -> torch.nn.Module:
        if self.model_type == "bilstm_cnn":
            return MouseAuthenticationModel(
                timing_input_dim=len(self.feature_config.timing_features),
                movement_input_dim=len(self.feature_config.movement_features),
                config=self.bilstm_config,
            )
        if self.model_type == "siamese_tcn":
            input_dim = len(self.feature_config.timing_features) + len(self.feature_config.movement_features)
            return SiameseTCNModel(input_dim=input_dim, config=self.siamese_config)
        raise ValueError("model_type must be one of: bilstm_cnn, siamese_tcn")

    def _build_data_bundle(
        self,
        *,
        random_seed: int,
        split_seed: int | None = None,
    ) -> Any:
        if self.model_type == "bilstm_cnn":
            return create_mouse_authentication_dataloaders(
                events_source=self.events_path,
                target_user_id=self.target_user_id,
                feature_config=self.feature_config,
                bank_name=self.bank_name,
                batch_size=self.training_config.batch_size,
                validation_fraction=self.training_config.validation_fraction,
                random_seed=random_seed if split_seed is None else split_seed,
                heldout_validation_fraction=self.training_config.heldout_validation_fraction,
                split_seed=split_seed,
            )
        return create_siamese_dataloaders(
            events_source=self.events_path,
            target_user_id=self.target_user_id,
            feature_config=self.feature_config,
            bank_name=self.bank_name,
            batch_size=self.training_config.batch_size,
            validation_fraction=self.training_config.validation_fraction,
            random_seed=random_seed,
            heldout_validation_fraction=self.training_config.heldout_validation_fraction,
            split_seed=split_seed,
        )

    @staticmethod
    def compute_weight_update(global_weights: StateDict, local_weights: StateDict) -> StateDict:
        update: StateDict = {}
        for key, global_tensor in global_weights.items():
            if key not in local_weights:
                raise KeyError(f"Missing key '{key}' in local model weights")
            update[key] = local_weights[key].detach() - global_tensor.detach()
        return update

    def local_train(
        self,
        global_model_weights: StateDict,
        *,
        round_seed: int,
        local_epochs: int,
        poison_labels: bool = False,
        poison_rate: float = 0.0,
        split_seed: int | None = None,
    ) -> tuple[ClientUpdate, Any]:
        model = self._initialize_model()
        model.load_state_dict(global_model_weights, strict=True)

        local_config = MouseAuthenticationTrainingConfig(
            batch_size=self.training_config.batch_size,
            learning_rate=self.training_config.learning_rate,
            weight_decay=self.training_config.weight_decay,
            epochs=local_epochs,
            early_stopping_patience=self.training_config.early_stopping_patience,
            early_stopping_min_delta=self.training_config.early_stopping_min_delta,
            validation_fraction=self.training_config.validation_fraction,
            heldout_validation_fraction=self.training_config.heldout_validation_fraction,
            random_seed=round_seed,
            decision_threshold=self.training_config.decision_threshold,
            device=self.training_config.device,
        )

        data_bundle = self._build_data_bundle(
            random_seed=round_seed,
            split_seed=split_seed,
        )

        if poison_labels and poison_rate > 0.0 and self.model_type == "bilstm_cnn":
            dataset = data_bundle.train_loader.dataset
            labels = dataset._labels.detach().cpu().numpy()
            noisy = inject_label_noise(labels, noise_rate=poison_rate, seed=round_seed)
            dataset._labels = torch.as_tensor(noisy, dtype=torch.float32)
        elif poison_labels and poison_rate > 0.0 and self.model_type == "siamese_tcn":
            if not isinstance(data_bundle, SiameseDataBundle):
                raise TypeError("Siamese poisoning requires SiameseDataBundle")

            # Poison pair supervision used by contrastive training.
            pair_dataset = data_bundle.pair_train_loader.dataset
            pair_labels = np.asarray(pair_dataset._pair_labels, dtype=np.float32)
            pair_labels_binary = ((pair_labels + 1.0) / 2.0).astype(np.float32)
            noisy_pair_binary = inject_label_noise(
                pair_labels_binary,
                noise_rate=poison_rate,
                seed=round_seed,
            )
            pair_dataset._pair_labels = (noisy_pair_binary * 2.0 - 1.0).astype(np.float32)

            # Also poison train labels used for reference-embedding selection.
            noisy_train_labels = inject_label_noise(
                data_bundle.train_labels,
                noise_rate=poison_rate,
                seed=round_seed + 1,
            )
            data_bundle.train_labels[:] = noisy_train_labels

        if self.model_type == "bilstm_cnn":
            trainer = MouseAuthenticationTrainer(model=model, config=local_config)
            self._configure_fl_loss(trainer=trainer, data_bundle=data_bundle)
            BilstmLocalClient.local_train(
                trainer=trainer,
                train_loader=data_bundle.train_loader,
                validation_loader=data_bundle.validation_loader,
            )
            validation = BilstmLocalClient.local_validate(
                trainer=trainer,
                validation_loader=data_bundle.validation_loader,
            )
            state = trainer.model.state_dict()
            update = ClientUpdate(
                bank_name=self.bank_name,
                weights={k: v.detach().clone() for k, v in state.items()},
                local_model_weights={k: v.detach().clone() for k, v in state.items()},
                sample_count=int(data_bundle.train_size),
                validation_metrics=asdict(validation.metrics),
                thresholds={
                    "decision_threshold": float(validation.threshold),
                    "eer_threshold": float(validation.metrics.eer_threshold),
                },
                reference_embedding=None,
                train_size=int(data_bundle.train_size),
                validation_size=int(data_bundle.validation_size),
                test_size=int(data_bundle.test_size),
            )
            return update, data_bundle

        trainer = SiameseTCNTrainer(model=model, config=local_config)
        self._configure_fl_loss(trainer=trainer, data_bundle=data_bundle)
        SiameseLocalClient.local_train(trainer=trainer, bundle=data_bundle)
        validation = SiameseLocalClient.local_validate(
            trainer=trainer,
            validation_loader=data_bundle.session_val_loader,
        )
        state = trainer.model.state_dict()
        ref = trainer.reference_embedding
        update = ClientUpdate(
            bank_name=self.bank_name,
            weights={k: v.detach().clone() for k, v in state.items()},
            local_model_weights={k: v.detach().clone() for k, v in state.items()},
            sample_count=int(data_bundle.train_size),
            validation_metrics=asdict(validation.metrics),
            thresholds={
                "decision_threshold": float(validation.threshold),
                "eer_threshold": float(validation.metrics.eer_threshold),
            },
            reference_embedding=None if ref is None else ref.copy(),
            train_size=int(data_bundle.train_size),
            validation_size=int(data_bundle.validation_size),
            test_size=int(data_bundle.test_size),
            training_diagnostics=trainer.training_diagnostics,
        )
        return update, data_bundle
