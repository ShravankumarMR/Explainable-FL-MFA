from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Mapping

import numpy as np
import torch

StateDict = dict[str, torch.Tensor]


@dataclass(frozen=True)
class PersonalizationConfig:
    mode: str = "blend"  # blend | finetune | none
    alpha: float = 0.7
    finetune_epochs: int = 1


def _clone(weights: Mapping[str, torch.Tensor]) -> StateDict:
    return {key: value.detach().clone() for key, value in weights.items()}


def personalize_model(
    global_model: Mapping[str, torch.Tensor],
    local_model: Mapping[str, torch.Tensor],
    alpha: float,
) -> StateDict:
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError("alpha must be in [0, 1]")

    personalized: StateDict = {}
    for key, global_tensor in global_model.items():
        if key not in local_model:
            raise KeyError(f"Missing key '{key}' in local_model")
        local_tensor = local_model[key]
        personalized[key] = alpha * global_tensor.detach() + (1.0 - alpha) * local_tensor.detach()
    return _clone(personalized)


def finetune_local_model(
    global_model: Mapping[str, torch.Tensor],
    local_train_fn: Callable[[StateDict, int], StateDict],
    *,
    finetune_epochs: int,
) -> StateDict:
    if finetune_epochs <= 0:
        raise ValueError("finetune_epochs must be positive")
    return local_train_fn(_clone(global_model), finetune_epochs)


def select_adaptive_blend_alpha(
    candidate_metrics: Mapping[float, Mapping[str, float]],
    *,
    primary_metric: str = "eer",
) -> float:
    if not candidate_metrics:
        raise ValueError("At least one validation candidate is required")

    def selection_key(item: tuple[float, Mapping[str, float]]) -> tuple[float, float]:
        alpha, metrics = item
        if primary_metric not in metrics:
            raise KeyError(f"Missing primary validation metric: {primary_metric}")
        value = float(metrics[primary_metric])
        if not np.isfinite(value):
            raise ValueError("Validation metrics must be finite")
        return value, -alpha

    selected_alpha = min(candidate_metrics.items(), key=selection_key)[0]
    if not 0.0 <= selected_alpha <= 1.0:
        raise ValueError("adaptive blend alpha must be in [0, 1]")
    return float(selected_alpha)
