from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from sklearn.metrics import roc_auc_score

from app.agents.biometric.mouse_authentication.metrics import (
    compute_classification_metrics,
    compute_equal_error_rate,
    compute_operating_point_metrics,
)

PolicyVariant = Literal[
    "similarity_only",
    "similarity_anomaly",
    "three_signal",
    "independent_anomaly",
    "independent_three_signal",
]
POLICY_VARIANTS: tuple[str, ...] = (
    "similarity_only",
    "similarity_anomaly",
    "three_signal",
)
INDEPENDENT_POLICY_VARIANTS: tuple[str, ...] = (
    "independent_anomaly",
    "independent_three_signal",
)
OVERRIDE_VARIANT = "three_signal_override"


@dataclass(frozen=True)
class PolicyThresholds:
    similarity: float
    anomaly: float
    quality: float = 0.75
    override_similarity: float | None = None


@dataclass(frozen=True)
class PolicyResult:
    actions: tuple[str, ...]
    accepted: np.ndarray
    anomalous: np.ndarray
    low_quality: np.ndarray


def fit_anomaly_threshold(genuine_distances: np.ndarray) -> dict[str, float | int]:
    distances = np.asarray(genuine_distances, dtype=np.float64).reshape(-1)
    if distances.size == 0:
        raise ValueError("At least one genuine training distance is required")
    if not np.isfinite(distances).all() or np.any(distances < 0.0):
        raise ValueError("Genuine training distances must be finite and non-negative")

    median = float(np.median(distances))
    mad = float(np.median(np.abs(distances - median)))
    robust_sigma = 1.4826 * mad
    threshold = median + 3.0 * robust_sigma
    if threshold <= median:
        threshold = float(np.quantile(distances, 0.95))
    if threshold <= 0.0:
        threshold = max(float(distances.max()), 1e-6)
    return {
        "median": median,
        "mad": mad,
        "threshold": threshold,
        "sample_count": int(distances.size),
    }


def fit_quality_event_count_cutoff(
    validation_event_counts: np.ndarray,
    *,
    target_review_rate: float = 0.10,
) -> dict[str, float | int]:
    counts = np.asarray(validation_event_counts, dtype=np.float64).reshape(-1)
    if counts.size == 0:
        raise ValueError("At least one validation event count is required")
    if not np.isfinite(counts).all() or np.any(counts < 0.0):
        raise ValueError("Validation event counts must be finite and non-negative")
    if not 0.0 < target_review_rate < 1.0:
        raise ValueError("target_review_rate must be in (0, 1)")
    if not np.equal(counts, np.floor(counts)).all():
        raise ValueError("Validation event counts must be integers")

    desired_reviews = max(1, int(np.ceil(counts.size * target_review_rate)))
    cutoff = int(np.partition(counts, desired_reviews - 1)[desired_reviews - 1]) + 1
    review_count = int(np.sum(counts < cutoff))
    return {
        "event_count_cutoff": cutoff,
        "target_review_rate": float(target_review_rate),
        "validation_session_count": int(counts.size),
        "validation_review_count": review_count,
        "validation_review_rate": float(review_count / counts.size),
    }


def session_quality_score(
    event_count: int,
    *,
    minimum_quality_events: int = 16,
    quality_threshold: float = 0.75,
) -> tuple[float, tuple[str, ...]]:
    if minimum_quality_events < 1:
        raise ValueError("minimum_quality_events must be positive")
    if event_count < 0:
        raise ValueError("event_count must be non-negative")
    if not 0.0 <= quality_threshold <= 1.0:
        raise ValueError("quality_threshold must be in [0, 1]")
    score = min(float(event_count) / float(minimum_quality_events), 1.0)
    reasons = ("too_few_events",) if score < quality_threshold else ()
    return score, reasons


def apply_policy(
    similarity_scores: np.ndarray,
    anomaly_scores: np.ndarray,
    quality_scores: np.ndarray,
    *,
    thresholds: PolicyThresholds,
    variant: str,
) -> PolicyResult:
    if variant not in (*POLICY_VARIANTS, *INDEPENDENT_POLICY_VARIANTS, OVERRIDE_VARIANT):
        raise ValueError(f"Unknown policy variant: {variant}")
    similarity = _as_vector(similarity_scores, "similarity_scores")
    anomaly = _as_vector(anomaly_scores, "anomaly_scores")
    quality = _as_vector(quality_scores, "quality_scores")
    if similarity.size == 0 or similarity.size != anomaly.size or similarity.size != quality.size:
        raise ValueError("Policy signal arrays must be non-empty and have equal lengths")
    if np.any((similarity < 0.0) | (similarity > 1.0)):
        raise ValueError("similarity_scores must be in [0, 1]")
    if np.any(anomaly < 0.0):
        raise ValueError("anomaly_scores must be non-negative")
    if np.any((quality < 0.0) | (quality > 1.0)):
        raise ValueError("quality_scores must be in [0, 1]")
    max_threshold = float(np.nextafter(np.float32(1.0), np.float32(np.inf)))
    if not 0.0 <= thresholds.similarity <= max_threshold:
        raise ValueError("similarity threshold must be in [0, 1] or the reject-all sentinel")
    if thresholds.anomaly < 0.0 or not np.isfinite(thresholds.anomaly):
        raise ValueError("anomaly threshold must be finite and non-negative")
    if not 0.0 <= thresholds.quality <= 1.0:
        raise ValueError("quality threshold must be in [0, 1]")

    anomalous = anomaly > thresholds.anomaly
    low_quality = quality < thresholds.quality
    accepted = np.zeros(similarity.shape, dtype=bool)
    actions: list[str] = []

    for index, score in enumerate(similarity):
        if variant in {"three_signal", "independent_three_signal", OVERRIDE_VARIANT} and low_quality[index]:
            actions.append("manual_review")
        elif score < thresholds.similarity:
            actions.append("trigger_mfa")
        elif variant in {
            "similarity_anomaly",
            "three_signal",
            "independent_anomaly",
            "independent_three_signal",
            OVERRIDE_VARIANT,
        } and anomalous[index]:
            override_threshold = thresholds.override_similarity
            can_override = (
                variant == OVERRIDE_VARIANT
                and override_threshold is not None
                and score >= override_threshold
            )
            if can_override:
                accepted[index] = True
                actions.append("allow")
            else:
                actions.append("trigger_mfa")
        else:
            accepted[index] = True
            actions.append("allow")

    return PolicyResult(
        actions=tuple(actions),
        accepted=accepted,
        anomalous=anomalous,
        low_quality=low_quality,
    )


def compute_policy_metrics(
    labels: np.ndarray,
    similarity_scores: np.ndarray,
    result: PolicyResult,
) -> dict[str, float | int | dict[str, int] | None]:
    label_values = _as_vector(labels, "labels")
    scores = _as_vector(similarity_scores, "similarity_scores")
    if label_values.size != scores.size or label_values.size != result.accepted.size:
        raise ValueError("Labels, scores, and policy results must have equal lengths")
    if not set(np.unique(label_values).tolist()).issubset({0.0, 1.0}):
        raise ValueError("labels must be binary, with genuine=1 and impostor=0")

    accepted = result.accepted.astype(np.float32)
    accuracy, precision, recall, f1 = compute_classification_metrics(
        label_values.astype(np.float32),
        accepted,
        decision_threshold=0.5,
    )
    operating_point = compute_operating_point_metrics(
        label_values.astype(np.float32),
        accepted,
        threshold=0.5,
    )
    eer, eer_threshold = compute_equal_error_rate(label_values.astype(np.float32), scores.astype(np.float32))
    roc_auc = (
        float(roc_auc_score(label_values.astype(np.int32), scores.astype(np.float32)))
        if np.unique(label_values).size == 2
        else None
    )
    action_counts = {
        action: int(result.actions.count(action))
        for action in ("allow", "trigger_mfa", "manual_review")
    }
    return {
        "session_count": int(label_values.size),
        "genuine_count": int(np.sum(label_values == 1.0)),
        "impostor_count": int(np.sum(label_values == 0.0)),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "far": float(operating_point.far),
        "frr": float(operating_point.frr),
        "similarity_eer": float(eer),
        "similarity_eer_threshold": float(eer_threshold),
        "similarity_roc_auc": roc_auc,
        "action_counts": action_counts,
        "review_rate": float(action_counts["manual_review"] / label_values.size),
        "coverage": float(1.0 - action_counts["manual_review"] / label_values.size),
        "confidence_intervals_95": _bootstrap_rate_intervals(
            label_values.astype(np.int8),
            result.accepted.astype(np.int8),
        ),
        "outlier_precision": None,
        "outlier_recall": None,
        "outlier_metrics_note": "No independent is_outlier ground-truth labels are available in the bank data.",
    }


def _bootstrap_rate_intervals(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any] | None:
    sample_count = int(labels.size)
    if sample_count < 20:
        return None
    rng = np.random.default_rng(42)
    sample_indices = rng.integers(0, sample_count, size=(500, sample_count))
    sampled_labels = labels[sample_indices]
    sampled_predictions = predictions[sample_indices]
    tp = np.sum((sampled_labels == 1) & (sampled_predictions == 1), axis=1)
    tn = np.sum((sampled_labels == 0) & (sampled_predictions == 0), axis=1)
    fp = np.sum((sampled_labels == 0) & (sampled_predictions == 1), axis=1)
    fn = np.sum((sampled_labels == 1) & (sampled_predictions == 0), axis=1)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fn) > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    rates = {
        "accuracy": (tp + tn) / sample_count,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "far": np.divide(fp, fp + tn, out=np.zeros_like(precision), where=(fp + tn) > 0),
        "frr": np.divide(fn, fn + tp, out=np.zeros_like(precision), where=(fn + tp) > 0),
    }
    return {
        name: {
            "lower_95": float(np.quantile(values, 0.025)),
            "upper_95": float(np.quantile(values, 0.975)),
            "method": "paired_session_bootstrap",
            "replicates": 500,
        }
        for name, values in rates.items()
    }


def _as_vector(values: np.ndarray, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64).reshape(-1)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} must contain only finite values")
    return result
