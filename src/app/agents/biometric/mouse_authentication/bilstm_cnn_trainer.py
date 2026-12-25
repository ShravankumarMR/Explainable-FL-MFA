from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from app.agents.biometric.mouse_authentication.config import MouseAuthenticationTrainingConfig
from app.agents.biometric.mouse_authentication.metrics import (
    compute_authentication_metrics,
    compute_classification_metrics,
)
from app.agents.biometric.mouse_authentication.bilstm_cnn_model import MouseAuthenticationModel


@dataclass(frozen=True)
class EpochMetrics:
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    eer: float
    eer_threshold: float


class MouseAuthenticationTrainer:
    def __init__(
        self,
        model: MouseAuthenticationModel,
        config: MouseAuthenticationTrainingConfig | None = None,
    ) -> None:
        self._config = config or MouseAuthenticationTrainingConfig()
        self._device = torch.device(self._config.device or _detect_device())
        self._model = model.to(self._device)
        self._criterion = nn.BCEWithLogitsLoss()
        self._optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=self._config.learning_rate,
            weight_decay=self._config.weight_decay,
        )
        self._decision_threshold = float(self._config.decision_threshold)

    @property
    def model(self) -> MouseAuthenticationModel:
        return self._model

    @property
    def decision_threshold(self) -> float:
        return self._decision_threshold

    def fit(
        self,
        train_loader: torch.utils.data.DataLoader,
        validation_loader: torch.utils.data.DataLoader,
    ) -> dict[str, list[EpochMetrics]]:
        self._configure_class_balanced_loss(train_loader)
        history = {"train": [], "validation": []}
        best_state = deepcopy(self._model.state_dict())
        best_validation_loss = float("inf")

        for _ in range(self._config.epochs):
            train_metrics = self._run_epoch(train_loader, training=True)
            validation_metrics = self._run_epoch(validation_loader, training=False)

            history["train"].append(train_metrics)
            history["validation"].append(validation_metrics)

            if validation_metrics.loss < best_validation_loss:
                best_validation_loss = validation_metrics.loss
                best_state = deepcopy(self._model.state_dict())

        self._model.load_state_dict(best_state)
        return history

    def calibrate_decision_threshold(self, calibration_loader: DataLoader) -> float:
        labels, probabilities = self._collect_labels_and_probabilities(calibration_loader)
        self._decision_threshold = _select_decision_threshold(
            labels,
            probabilities,
            default=self._decision_threshold,
        )
        return self._decision_threshold

    def collect_evaluation_outputs(self, data_loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        return self._collect_labels_and_probabilities(data_loader)

    def evaluate(self, data_loader: torch.utils.data.DataLoader) -> EpochMetrics:
        return self._run_epoch(data_loader, training=False)

    def predict_probabilities(self, data_loader: torch.utils.data.DataLoader) -> np.ndarray:
        self._model.eval()
        probabilities: list[np.ndarray] = []

        with torch.inference_mode():
            for batch in data_loader:
                logits = self._forward_batch(batch)
                probabilities.append(torch.sigmoid(logits).cpu().numpy())

        if not probabilities:
            return np.empty(0, dtype=np.float32)
        return np.concatenate(probabilities).astype(np.float32)

    def predict_session_probability(
        self,
        timing_sequence: torch.Tensor,
        movement_sequence: torch.Tensor,
        length: int,
    ) -> float:
        batch = {
            "timing_sequence": timing_sequence.unsqueeze(0),
            "movement_sequence": movement_sequence.unsqueeze(0),
            "length": torch.tensor([length], dtype=torch.int64),
        }
        self._model.eval()
        with torch.inference_mode():
            logits = self._forward_batch(batch)
        return float(torch.sigmoid(logits)[0].cpu().item())

    def _collect_labels_and_probabilities(
        self,
        data_loader: DataLoader,
    ) -> tuple[np.ndarray, np.ndarray]:
        self._model.eval()
        labels_accumulator: list[np.ndarray] = []
        probability_accumulator: list[np.ndarray] = []

        with torch.inference_mode():
            for batch in data_loader:
                labels = batch["label"].to(self._device)
                logits = self._forward_batch(batch)
                labels_accumulator.append(labels.detach().cpu().numpy().astype(np.float32))
                probability_accumulator.append(
                    torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)
                )

        if not labels_accumulator:
            raise ValueError("Data loader produced no batches")

        labels_array = np.concatenate(labels_accumulator)
        probabilities = np.concatenate(probability_accumulator)
        return labels_array, probabilities

    def _run_epoch(
        self,
        data_loader: torch.utils.data.DataLoader,
        *,
        training: bool,
        return_outputs: bool = False,
    ) -> EpochMetrics | tuple[EpochMetrics, np.ndarray, np.ndarray]:
        if training:
            self._model.train()
        else:
            self._model.eval()

        total_loss = 0.0
        total_examples = 0
        labels_accumulator: list[np.ndarray] = []
        probability_accumulator: list[np.ndarray] = []

        context_manager = torch.enable_grad if training else torch.inference_mode
        with context_manager():
            for batch in data_loader:
                labels = batch["label"].to(self._device)
                logits = self._forward_batch(batch)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("BiLSTM-CNN produced non-finite logits")
                loss = self._criterion(logits, labels)
                if not torch.isfinite(loss):
                    raise FloatingPointError("BiLSTM-CNN produced a non-finite loss")

                if training:
                    self._optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
                    if any(
                        parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                        for parameter in self._model.parameters()
                    ):
                        raise FloatingPointError("BiLSTM-CNN produced non-finite gradients")
                    self._optimizer.step()

                batch_size = int(labels.shape[0])
                total_loss += float(loss.detach().cpu().item()) * batch_size
                total_examples += batch_size
                labels_accumulator.append(labels.detach().cpu().numpy())
                probability_accumulator.append(torch.sigmoid(logits).detach().cpu().numpy())

        if total_examples == 0:
            raise ValueError("Data loader produced no batches")

        labels_array = np.concatenate(labels_accumulator).astype(np.float32)
        probabilities = np.concatenate(probability_accumulator).astype(np.float32)
        if not np.isfinite(probabilities).all():
            raise FloatingPointError("BiLSTM-CNN produced non-finite probabilities")
        epoch_metrics = _build_epoch_metrics(
            labels=labels_array,
            probabilities=probabilities,
            loss=total_loss / total_examples,
            decision_threshold=self._decision_threshold,
        )
        if return_outputs:
            return epoch_metrics, labels_array, probabilities
        return epoch_metrics

    def _configure_class_balanced_loss(self, train_loader: DataLoader) -> None:
        labels = _extract_loader_labels(train_loader)
        if labels.size == 0:
            return
        positives = float(np.sum(labels == 1.0))
        negatives = float(np.sum(labels == 0.0))
        if positives <= 0.0 or negatives <= 0.0:
            return

        pos_weight_value = max(negatives / positives, 1.0)
        pos_weight = torch.tensor(pos_weight_value, dtype=torch.float32, device=self._device)
        self._criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def _forward_batch(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        timing_sequence = batch["timing_sequence"].to(self._device)
        movement_sequence = batch["movement_sequence"].to(self._device)
        lengths = batch["length"].to(self._device)
        return self._model(timing_sequence, movement_sequence, lengths)


def _detect_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _build_epoch_metrics(
    *,
    labels: np.ndarray,
    probabilities: np.ndarray,
    loss: float,
    decision_threshold: float,
) -> EpochMetrics:
    metrics = compute_authentication_metrics(
        labels,
        probabilities,
        decision_threshold=decision_threshold,
    )
    return EpochMetrics(
        loss=loss,
        accuracy=metrics.accuracy,
        precision=metrics.precision,
        recall=metrics.recall,
        f1=metrics.f1,
        eer=metrics.eer,
        eer_threshold=metrics.eer_threshold,
    )


def _select_decision_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    default: float,
) -> float:
    if labels.size == 0:
        return default
    if np.unique(labels).size < 2:
        return default

    unique_thresholds = np.unique(probabilities.astype(np.float32))
    if unique_thresholds.size == 0:
        return default

    if unique_thresholds.size > 200:
        unique_thresholds = np.linspace(
            float(probabilities.min()),
            float(probabilities.max()),
            num=200,
            dtype=np.float32,
        )

    best_threshold = float(default)
    best_f1 = -1.0
    best_recall = -1.0
    best_precision = -1.0

    for threshold in unique_thresholds:
        _, precision, recall, f1 = compute_classification_metrics(
            labels,
            probabilities,
            decision_threshold=float(threshold),
        )
        if f1 > best_f1 or (
            f1 == best_f1 and (recall > best_recall or (recall == best_recall and precision > best_precision))
        ):
            best_f1 = f1
            best_recall = recall
            best_precision = precision
            best_threshold = float(threshold)

    return best_threshold


def _extract_loader_labels(train_loader: DataLoader) -> np.ndarray:
    dataset = getattr(train_loader, "dataset", None)
    if dataset is not None and hasattr(dataset, "labels"):
        labels_tensor = getattr(dataset, "labels")
        if isinstance(labels_tensor, torch.Tensor):
            return labels_tensor.detach().cpu().numpy().astype(np.float32)
    if dataset is not None and hasattr(dataset, "_labels"):
        labels_tensor = getattr(dataset, "_labels")
        if isinstance(labels_tensor, torch.Tensor):
            return labels_tensor.detach().cpu().numpy().astype(np.float32)

    labels: list[np.ndarray] = []
    for batch in train_loader:
        labels.append(batch["label"].detach().cpu().numpy().astype(np.float32))
    if not labels:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(labels)