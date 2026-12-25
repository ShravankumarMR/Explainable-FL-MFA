from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_curve


@dataclass(frozen=True)
class AuthenticationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    eer: float
    eer_threshold: float


@dataclass(frozen=True)
class OperatingPointMetrics:
    threshold: float
    far: float
    frr: float


@dataclass(frozen=True)
class RocDetCurve:
    thresholds: list[float]
    fpr: list[float]
    tpr: list[float]
    fnr: list[float]


def _sanitize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float32)
    values = np.nan_to_num(values, nan=0.0, posinf=1.0, neginf=0.0)
    return np.clip(values, 0.0, 1.0)


def compute_authentication_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    decision_threshold: float = 0.5,
) -> AuthenticationMetrics:
    safe_probabilities = _sanitize_probabilities(probabilities)
    accuracy, precision, recall, f1 = compute_classification_metrics(
        labels,
        safe_probabilities,
        decision_threshold=decision_threshold,
    )
    eer, eer_threshold = compute_equal_error_rate(labels, safe_probabilities)
    return AuthenticationMetrics(
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
        eer=eer,
        eer_threshold=eer_threshold,
    )


def compute_classification_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    decision_threshold: float = 0.5,
) -> tuple[float, float, float, float]:
    label_values = labels.astype(np.float32)
    safe_probabilities = _sanitize_probabilities(probabilities)
    predictions = (safe_probabilities >= decision_threshold).astype(np.float32)

    true_positives = float(np.sum((predictions == 1.0) & (label_values == 1.0)))
    false_positives = float(np.sum((predictions == 1.0) & (label_values == 0.0)))
    false_negatives = float(np.sum((predictions == 0.0) & (label_values == 1.0)))

    precision_denominator = true_positives + false_positives
    recall_denominator = true_positives + false_negatives

    precision = true_positives / precision_denominator if precision_denominator > 0.0 else 0.0
    recall = true_positives / recall_denominator if recall_denominator > 0.0 else 0.0
    f1_denominator = precision + recall
    f1 = 2.0 * precision * recall / f1_denominator if f1_denominator > 0.0 else 0.0
    accuracy = float((predictions == label_values).mean())
    return accuracy, precision, recall, f1


def compute_equal_error_rate(labels: np.ndarray, probabilities: np.ndarray) -> tuple[float, float]:
    label_values = np.asarray(labels, dtype=np.float32)
    safe_probabilities = _sanitize_probabilities(probabilities)
    unique_labels = np.unique(label_values)
    if unique_labels.size < 2:
        return 0.0, 0.5

    false_positive_rate, true_positive_rate, thresholds = roc_curve(label_values, safe_probabilities)
    false_negative_rate = 1.0 - true_positive_rate
    index = int(np.argmin(np.abs(false_positive_rate - false_negative_rate)))
    eer = float((false_positive_rate[index] + false_negative_rate[index]) / 2.0)
    threshold = float(thresholds[index])
    return eer, threshold


def compute_operating_point_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    threshold: float,
) -> OperatingPointMetrics:
    label_values = labels.astype(np.float32)
    safe_probabilities = _sanitize_probabilities(probabilities)
    predictions = (safe_probabilities >= threshold).astype(np.float32)

    negatives = float(np.sum(label_values == 0.0))
    positives = float(np.sum(label_values == 1.0))
    false_accepts = float(np.sum((predictions == 1.0) & (label_values == 0.0)))
    false_rejects = float(np.sum((predictions == 0.0) & (label_values == 1.0)))

    far = false_accepts / negatives if negatives > 0.0 else 0.0
    frr = false_rejects / positives if positives > 0.0 else 0.0
    return OperatingPointMetrics(threshold=float(threshold), far=float(far), frr=float(frr))


def compute_roc_det_curve(labels: np.ndarray, probabilities: np.ndarray) -> RocDetCurve:
    label_values = np.asarray(labels, dtype=np.float32)
    safe_probabilities = _sanitize_probabilities(probabilities)
    unique_labels = np.unique(label_values)
    if unique_labels.size < 2:
        return RocDetCurve(thresholds=[], fpr=[], tpr=[], fnr=[])

    false_positive_rate, true_positive_rate, thresholds = roc_curve(label_values, safe_probabilities)
    false_negative_rate = 1.0 - true_positive_rate
    return RocDetCurve(
        thresholds=thresholds.astype(np.float64).tolist(),
        fpr=false_positive_rate.astype(np.float64).tolist(),
        tpr=true_positive_rate.astype(np.float64).tolist(),
        fnr=false_negative_rate.astype(np.float64).tolist(),
    )