from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

StateDict = dict[str, torch.Tensor]


@dataclass(frozen=True)
class SecureAggregationConfig:
    mode: str = "clip_noise"  # clip_noise | noise_only | none
    max_norm: float = 10.0
    sigma: float = 1e-3
    seed: int = 42


def _clone_weights(weights: Mapping[str, torch.Tensor]) -> StateDict:
    return {key: value.detach().clone() for key, value in weights.items()}


def _global_l2_norm(weights: Mapping[str, torch.Tensor]) -> float:
    sq_sum = 0.0
    for tensor in weights.values():
        sq_sum += float(torch.sum(tensor.detach().float() ** 2).item())
    return float(np.sqrt(max(sq_sum, 0.0)))


def clip_weights(weights: Mapping[str, torch.Tensor], max_norm: float) -> StateDict:
    if max_norm <= 0.0:
        raise ValueError("max_norm must be > 0")
    clipped = _clone_weights(weights)
    current_norm = _global_l2_norm(clipped)
    if current_norm <= max_norm or current_norm == 0.0:
        return clipped

    scale = max_norm / current_norm
    for key, tensor in clipped.items():
        clipped[key] = tensor * scale
    return clipped


def add_noise(weights: Mapping[str, torch.Tensor], sigma: float, *, seed: int = 42) -> StateDict:
    if sigma < 0.0:
        raise ValueError("sigma must be >= 0")
    noisy = _clone_weights(weights)
    if sigma == 0.0:
        return noisy


    rng = np.random.default_rng(seed)
    for key, tensor in noisy.items():
        if not tensor.is_floating_point() or key.endswith("running_var"):
            continue
        noise = rng.normal(0.0, sigma, size=tuple(tensor.shape)).astype(np.float32)
        noise_tensor = torch.as_tensor(noise, dtype=tensor.dtype, device=tensor.device)
        noisy[key] = tensor + noise_tensor
    return noisy


def clamp_batch_norm_variances(
    weights: Mapping[str, torch.Tensor],
    *,
    minimum: float = 1e-6,
) -> tuple[StateDict, int]:
    if minimum <= 0.0:
        raise ValueError("minimum must be > 0")
    sanitized = _clone_weights(weights)
    clamped_values = 0
    for key, tensor in sanitized.items():
        if key.endswith("running_var"):
            clamped_values += int(torch.count_nonzero(tensor < minimum).item())
            sanitized[key] = tensor.clamp_min(minimum)
    return sanitized, clamped_values


def _fedavg(client_weights: list[Mapping[str, torch.Tensor]], client_sizes: list[int]) -> StateDict:
    if not client_weights:
        raise ValueError("client_weights must not be empty")
    if len(client_weights) != len(client_sizes):
        raise ValueError("client_weights and client_sizes must have the same length")

    total = int(sum(client_sizes))
    if total <= 0:
        raise ValueError("Sum of client_sizes must be positive")

    keys = list(client_weights[0].keys())
    aggregated: StateDict = {}
    for key in keys:
        accumulator: torch.Tensor | None = None
        for weights, size in zip(client_weights, client_sizes):
            if key not in weights:
                raise KeyError(f"Missing key '{key}' in one client update")
            weighted = weights[key].detach().float() * (float(size) / float(total))
            accumulator = weighted if accumulator is None else (accumulator + weighted)
        if accumulator is None:
            raise RuntimeError("Unable to aggregate client weights")
        aggregated[key] = accumulator.to(dtype=client_weights[0][key].dtype)
    return aggregated


def secure_aggregate(
    client_weights: list[Mapping[str, torch.Tensor]],
    client_sizes: list[int],
    *,
    mode: str = "clip_noise",
    max_norm: float = 10.0,
    sigma: float = 1e-3,
    seed: int = 42,
    global_weights: Mapping[str, torch.Tensor] | None = None,
    parameter_names: set[str] | None = None,
) -> tuple[StateDict, dict[str, float | str]]:
    if mode == "update_clip_noise":
        if global_weights is None or not parameter_names:
            raise ValueError("update_clip_noise requires global weights and model parameter names")
        if not client_weights or len(client_weights) != len(client_sizes):
            raise ValueError("Client weights and sample counts must be non-empty and match")
        if not parameter_names.issubset(global_weights):
            raise ValueError("Model parameters must be present in global weights")
        for key, tensor in global_weights.items():
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"Non-finite global weights for key '{key}'")
        updates: list[StateDict] = []
        clipped_count = 0
        for index, weights in enumerate(client_weights):
            if set(weights) != set(global_weights):
                raise ValueError("Client and global model states must have identical keys")
            for key, tensor in weights.items():
                if not torch.isfinite(tensor).all():
                    raise FloatingPointError(f"Non-finite client weights for key '{key}'")
            delta = {
                key: weights[key].detach() - global_weights[key].detach()
                for key in global_weights
                if key in parameter_names
            }
            if any(not tensor.is_floating_point() for tensor in delta.values()):
                raise TypeError("Model parameters must be floating point")
            if _global_l2_norm(delta) > max_norm:
                clipped_count += 1
            updates.append(add_noise(clip_weights(delta, max_norm), sigma, seed=seed + index))
        mean_update = _fedavg(updates, client_sizes)
        aggregated = _fedavg(client_weights, client_sizes)
        for key in mean_update:
            aggregated[key] = global_weights[key].detach() + mean_update[key]
        aggregated, clamped_variance_values = clamp_batch_norm_variances(aggregated)
        return aggregated, {
            "mode": mode,
            "max_norm": float(max_norm),
            "sigma": float(sigma),
            "client_count": float(len(client_weights)),
            "clipped_client_count": float(clipped_count),
            "batch_norm_variance_values_clamped": float(clamped_variance_values),
        }

    transformed: list[StateDict] = []

    for index, weights in enumerate(client_weights):
        updated = _clone_weights(weights)
        for key, tensor in updated.items():
            if not torch.isfinite(tensor).all():
                raise FloatingPointError(f"Non-finite client weights for key '{key}'")
        if mode == "clip_noise":
            updated = clip_weights(updated, max_norm=max_norm)
            updated = add_noise(updated, sigma=sigma, seed=seed + index)
        elif mode == "noise_only":
            updated = add_noise(updated, sigma=sigma, seed=seed + index)
        elif mode == "none":
            pass
        else:
            raise ValueError("mode must be one of: clip_noise, update_clip_noise, noise_only, none")
        transformed.append(updated)

    aggregated = _fedavg(transformed, client_sizes)
    aggregated, clamped_variance_values = clamp_batch_norm_variances(aggregated)
    diagnostics: dict[str, float | str] = {
        "mode": mode,
        "max_norm": float(max_norm),
        "sigma": float(sigma),
        "client_count": float(len(client_weights)),
        "batch_norm_variance_values_clamped": float(clamped_variance_values),
    }
    return aggregated, diagnostics
