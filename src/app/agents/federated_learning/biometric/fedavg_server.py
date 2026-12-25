from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Mapping

import torch

from app.agents.biometric.mouse_authentication.bilstm_cnn_model import MouseAuthenticationModel
from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationModelConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.federated_learning.biometric.secure_aggregation import secure_aggregate

StateDict = dict[str, torch.Tensor]


@dataclass(frozen=True)
class FedAvgServerConfig:
    model_type: str = "siamese_tcn"
    output_root: str = "outputs/federated_learning"
    pretrained_checkpoint: str | None = None
    secure_mode: str = "clip_noise"
    secure_max_norm: float = 10.0
    secure_sigma: float = 1e-3
    secure_seed: int = 42
    fedavg_temperature: float = 0.7


def initialize_global_model(
    *,
    model_type: str,
    feature_config: MouseSequenceFeatureConfig,
    bilstm_config: MouseAuthenticationModelConfig,
    siamese_config: SiameseTCNModelConfig,
) -> torch.nn.Module:
    normalized = model_type.strip().lower()
    if normalized == "bilstm_cnn":
        return MouseAuthenticationModel(
            timing_input_dim=len(feature_config.timing_features),
            movement_input_dim=len(feature_config.movement_features),
            config=bilstm_config,
        )
    if normalized == "siamese_tcn":
        input_dim = len(feature_config.timing_features) + len(feature_config.movement_features)
        return SiameseTCNModel(input_dim=input_dim, config=siamese_config)
    raise ValueError("model_type must be one of: bilstm_cnn, siamese_tcn")


def load_pretrained_weights(
    model: torch.nn.Module,
    checkpoint_path: Path,
) -> dict[str, object]:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Pretrained biometric checkpoint not found: {checkpoint_path}")

    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(raw, Mapping) and "model_state_dict" in raw:
        state_dict = raw["model_state_dict"]
    else:
        state_dict = raw
    if not isinstance(state_dict, Mapping):
        raise ValueError(f"Checkpoint does not contain a model state dict: {checkpoint_path}")

    expected_keys = list(model.state_dict().keys())
    loaded_keys = list(state_dict.keys())
    missing_keys = [key for key in expected_keys if key not in state_dict]
    unexpected_keys = [key for key in loaded_keys if key not in model.state_dict()]
    if missing_keys or unexpected_keys or expected_keys != loaded_keys:
        raise ValueError(
            "Pretrained checkpoint is incompatible with the selected model: "
            f"missing={missing_keys[:5]}, unexpected={unexpected_keys[:5]}"
        )

    model.load_state_dict(dict(state_dict), strict=True)
    return {
        "path": str(checkpoint_path.resolve()),
        "loaded_keys": len(loaded_keys),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
    }


def aggregate_weights(client_weights: list[Mapping[str, torch.Tensor]], client_sizes: list[int]) -> StateDict:
    if not client_weights:
        raise ValueError("client_weights must not be empty")
    if len(client_weights) != len(client_sizes):
        raise ValueError("client_weights and client_sizes must have the same length")

    total = int(sum(client_sizes))
    if total <= 0:
        raise ValueError("Total sample count must be positive")

    keys = list(client_weights[0].keys())
    for weights in client_weights[1:]:
        if list(weights.keys()) != keys:
            raise ValueError("All client weight dictionaries must have identical key ordering")

    aggregated: StateDict = {}
    for key in keys:
        accumulator: torch.Tensor | None = None
        for weights, size in zip(client_weights, client_sizes):
            part = weights[key].detach().float() * (float(size) / float(total))
            accumulator = part if accumulator is None else accumulator + part
        if accumulator is None:
            raise RuntimeError("Aggregation failed for key: {key}")
        if not torch.isfinite(accumulator).all():
            raise FloatingPointError(f"Non-finite aggregated weights for key '{key}'")
        aggregated[key] = accumulator.to(dtype=client_weights[0][key].dtype)
    return aggregated


def broadcast_global_model(model: torch.nn.Module) -> StateDict:
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def save_global_checkpoint(
    *,
    model: torch.nn.Module,
    output_root: Path,
    round_index: int,
    metrics: dict[str, object],
) -> Path:
    round_dir = output_root / f"round_{round_index}" / "global"
    round_dir.mkdir(parents=True, exist_ok=True)

    model_path = round_dir / "model.pt"
    metrics_path = round_dir / "metrics.json"

    torch.save({"model_state_dict": model.state_dict(), "round": round_index}, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model_path


class FedAvgServer:
    def __init__(
        self,
        *,
        config: FedAvgServerConfig,
        feature_config: MouseSequenceFeatureConfig,
        bilstm_config: MouseAuthenticationModelConfig,
        siamese_config: SiameseTCNModelConfig,
    ) -> None:
        self.config = config
        self.feature_config = feature_config
        self.bilstm_config = bilstm_config
        self.siamese_config = siamese_config
        self.output_root = Path(config.output_root)
        self.global_model = initialize_global_model(
            model_type=config.model_type,
            feature_config=feature_config,
            bilstm_config=bilstm_config,
            siamese_config=siamese_config,
        )
        self.transfer_metadata: dict[str, object] = {
            "enabled": False,
            "initialization_type": "random",
        }
        if config.pretrained_checkpoint is not None:
            self.transfer_metadata = {
                "enabled": True,
                "initialization_type": "pretrained",
                "model_type": config.model_type,
                **load_pretrained_weights(self.global_model, Path(config.pretrained_checkpoint)),
            }

    def broadcast_global_model(self) -> StateDict:
        return broadcast_global_model(self.global_model)

    def aggregate_weights(self, client_weights: list[Mapping[str, torch.Tensor]], client_sizes: list[int]) -> StateDict:
        return aggregate_weights(client_weights, client_sizes)

    def aggregate_secure(
        self,
        client_weights: list[Mapping[str, torch.Tensor]],
        client_sizes: list[int],
    ) -> tuple[StateDict, dict[str, float | str]]:
        return secure_aggregate(
            client_weights,
            client_sizes,
            mode=self.config.secure_mode,
            max_norm=self.config.secure_max_norm,
            sigma=self.config.secure_sigma,
            seed=self.config.secure_seed,
            global_weights=self.global_model.state_dict(),
            parameter_names={name for name, _ in self.global_model.named_parameters()},
        )

    def load_global_weights(self, state_dict: Mapping[str, torch.Tensor]) -> None:
        self.global_model.load_state_dict(dict(state_dict), strict=True)

    def apply_temperature(
        self,
        previous_global_weights: Mapping[str, torch.Tensor],
        aggregated_weights: Mapping[str, torch.Tensor],
    ) -> StateDict:
        alpha = float(self.config.fedavg_temperature)
        if alpha < 0.0 or alpha > 1.0:
            raise ValueError("fedavg_temperature must be in [0, 1]")
        blended: StateDict = {}
        for key, tensor in aggregated_weights.items():
            if key not in previous_global_weights:
                raise KeyError(f"Missing key '{key}' in previous_global_weights")
            blended[key] = (
                alpha * tensor.detach().float()
                + (1.0 - alpha) * previous_global_weights[key].detach().float()
            ).to(dtype=tensor.dtype)
            if not torch.isfinite(blended[key]).all():
                raise FloatingPointError(f"Non-finite global weights after blending for key '{key}'")
        return blended

    def save_global_checkpoint(
        self,
        *,
        round_index: int,
        metrics: dict[str, object],
    ) -> Path:
        payload = {
            "round": round_index,
            "model_type": self.config.model_type,
            "metrics": metrics,
            "feature_config": asdict(self.feature_config),
            "transfer_learning": self.transfer_metadata,
            "secure_aggregation": {
                "mode": self.config.secure_mode,
                "max_norm": self.config.secure_max_norm,
                "sigma": self.config.secure_sigma,
            },
            "fedavg_temperature": self.config.fedavg_temperature,
        }
        return save_global_checkpoint(
            model=self.global_model,
            output_root=self.output_root,
            round_index=round_index,
            metrics=payload,
        )
