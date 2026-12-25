from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

StateDict = dict[str, torch.Tensor]


@dataclass(frozen=True)
class SecurityConfig:
    enabled: bool = False
    max_update_norm: float = 250.0
    max_deviation_norm: float = 250.0
    clip_norm: float = 100.0
    poisoning_enabled: bool = False
    poisoning_bank: str = "bank_b"
    poisoning_rate: float = 0.0
    seed: int = 42


def _clone_weights(weights: Mapping[str, torch.Tensor]) -> StateDict:
    return {key: value.detach().clone() for key, value in weights.items()}


def _flatten_l2_norm(weights: Mapping[str, torch.Tensor]) -> float:
    sq_sum = 0.0
    for tensor in weights.values():
        sq_sum += float(torch.sum(tensor.detach().float() ** 2).item())
    return float(np.sqrt(max(sq_sum, 0.0)))


def _compute_update(global_weights: Mapping[str, torch.Tensor], local_weights: Mapping[str, torch.Tensor]) -> StateDict:
    update: StateDict = {}
    for key, global_tensor in global_weights.items():
        if key not in local_weights:
            raise KeyError(f"Missing key '{key}' in local_weights")
        update[key] = local_weights[key].detach() - global_tensor.detach()
    return update


def clip_updates(update_weights: Mapping[str, torch.Tensor], max_norm: float) -> StateDict:
    if max_norm <= 0.0:
        raise ValueError("max_norm must be > 0")

    clipped = _clone_weights(update_weights)
    norm = _flatten_l2_norm(clipped)
    if norm <= max_norm or norm == 0.0:
        return clipped

    scale = max_norm / norm
    for key, tensor in clipped.items():
        clipped[key] = tensor * scale
    return clipped


def detect_anomalous_update(
    global_weights: Mapping[str, torch.Tensor],
    local_weights: Mapping[str, torch.Tensor],
    *,
    max_update_norm: float,
    max_deviation_norm: float,
) -> dict[str, float | bool]:
    update = _compute_update(global_weights, local_weights)
    update_norm = _flatten_l2_norm(update)
    global_norm = _flatten_l2_norm(global_weights)
    # Deviation is measured as relative drift from global weights.
    deviation_norm = update_norm / max(global_norm, 1e-8)
    is_anomalous = bool(update_norm > max_update_norm or deviation_norm > max_deviation_norm)

    return {
        "is_anomalous": is_anomalous,
        "update_norm": float(update_norm),
        "deviation_norm": float(deviation_norm),
        "global_norm": float(global_norm),
        "max_update_norm": float(max_update_norm),
        "max_deviation_norm": float(max_deviation_norm),
    }


def reject_client_update(anomaly_report: Mapping[str, float | bool]) -> bool:
    return bool(anomaly_report.get("is_anomalous", False))


def inject_label_noise(labels: np.ndarray, *, noise_rate: float, seed: int = 42) -> np.ndarray:
    if noise_rate < 0.0 or noise_rate > 1.0:
        raise ValueError("noise_rate must be in [0, 1]")
    if labels.size == 0 or noise_rate == 0.0:
        return labels.copy()

    rng = np.random.default_rng(seed)
    noisy = labels.astype(np.float32).copy()
    count = int(round(labels.size * noise_rate))
    if count <= 0:
        return noisy

    indices = rng.choice(labels.size, size=count, replace=False)
    noisy[indices] = 1.0 - noisy[indices]
    return noisy
