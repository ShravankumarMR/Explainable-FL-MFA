from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np

from app.agents.biometric.mouse_authentication.metrics import (
    compute_classification_metrics,
    compute_equal_error_rate,
    compute_operating_point_metrics,
)
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import _select_decision_threshold


@dataclass(frozen=True)
class ThresholdSelectionResult:
    threshold: float
    f1: float
    precision: float
    recall: float
    far: float
    frr: float
    positive_predictions: int
    recovery_used: bool
    source: str


def _validate_binary_labels(labels: np.ndarray) -> np.ndarray:
    values = labels.astype(np.float32)
    unique = np.unique(values)
    if unique.size == 0:
        raise AssertionError("labels must not be empty")
    if not set(unique.tolist()).issubset({0.0, 1.0}):
        raise AssertionError(f"labels must be binary {{0,1}}; got {unique.tolist()}")
    return values


def _validate_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = probabilities.astype(np.float32)
    if values.size == 0:
        raise AssertionError("probabilities must not be empty")
    if not np.isfinite(values).all():
        raise AssertionError("probabilities must be finite")
    lower = float(values.min())
    upper = float(values.max())
    if lower < -1e-6 or upper > 1.0 + 1e-6:
        raise AssertionError(f"probabilities must be in [0,1]; got min={lower:.6f}, max={upper:.6f}")
    return np.clip(values, 0.0, 1.0)


def apply_threshold(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    values = _validate_probabilities(probabilities)
    return (values >= float(threshold)).astype(np.float32)


def compute_eer_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    labels_array = _validate_binary_labels(labels)
    probability_array = _validate_probabilities(probabilities)
    _, threshold = compute_equal_error_rate(labels_array, probability_array)
    return float(threshold)


def _score_threshold(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> ThresholdSelectionResult:
    predictions = apply_threshold(probabilities, threshold)
    accuracy, precision, recall, f1 = compute_classification_metrics(
        labels,
        probabilities,
        decision_threshold=float(threshold),
    )
    op = compute_operating_point_metrics(labels, probabilities, threshold=float(threshold))
    return ThresholdSelectionResult(
        threshold=float(threshold),
        f1=float(f1),
        precision=float(precision),
        recall=float(recall),
        far=float(op.far),
        frr=float(op.frr),
        positive_predictions=int(predictions.sum()),
        recovery_used=False,
        source="search",
    )


def compute_optimal_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    default: float = 0.5,
    recovery_thresholds: Iterable[float] = (0.1, 0.2, 0.3, 0.4, 0.5),
) -> ThresholdSelectionResult:
    labels_array = _validate_binary_labels(labels)
    probability_array = _validate_probabilities(probabilities)
    if np.unique(labels_array).size < 2:
        return _score_threshold(labels_array, probability_array, default)

    threshold_candidates = np.unique(probability_array)
    threshold_candidates = np.concatenate(
        [threshold_candidates, np.asarray([default, compute_eer_threshold(labels_array, probability_array)], dtype=np.float32)]
    )
    threshold_candidates = np.unique(threshold_candidates.astype(np.float32))

    if threshold_candidates.size > 200:
        threshold_candidates = np.linspace(
            float(probability_array.min()),
            float(probability_array.max()),
            num=200,
            dtype=np.float32,
        )

    best = max(
        (_score_threshold(labels_array, probability_array, float(candidate)) for candidate in threshold_candidates),
        key=lambda item: (item.f1, item.recall, -item.far, -item.frr, -abs(item.threshold - default)),
    )
    if best.positive_predictions > 0 and best.recall > 0.0:
        return best

    recovery = max(
        (_score_threshold(labels_array, probability_array, float(candidate)) for candidate in recovery_thresholds),
        key=lambda item: (item.f1, item.recall, -item.far, -item.frr, -abs(item.threshold - default)),
    )
    return ThresholdSelectionResult(
        threshold=float(recovery.threshold),
        f1=float(recovery.f1),
        precision=float(recovery.precision),
        recall=float(recovery.recall),
        far=float(recovery.far),
        frr=float(recovery.frr),
        positive_predictions=int(recovery.positive_predictions),
        recovery_used=True,
        source="recovery_sweep",
    )


def compute_far_constrained_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    max_far: float,
) -> ThresholdSelectionResult:
    labels_array = _validate_binary_labels(labels)
    probability_array = _validate_probabilities(probabilities)
    threshold = _select_decision_threshold(
        labels_array, probability_array, default=0.5, max_far=max_far
    )
    return replace(
        _score_threshold(labels_array, probability_array, threshold),
        source="validation_far_constraint",
    )