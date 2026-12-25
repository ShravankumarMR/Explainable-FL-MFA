from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def explain_feature_channels(
    *,
    query: np.ndarray,
    length: int,
    enrollment: np.ndarray,
    enrollment_lengths: Sequence[int],
    feature_names: Sequence[str],
    predict: Callable[[np.ndarray], np.ndarray],
) -> dict[str, Any]:
    """Approximate interventional SHAP values for complete feature channels."""
    import shap

    query = np.asarray(query, dtype=np.float32)
    enrollment = np.asarray(enrollment, dtype=np.float32)
    if (
        query.ndim != 2
        or enrollment.ndim != 3
        or enrollment.shape[1:] != query.shape
        or len(enrollment_lengths) != len(enrollment)
        or not len(enrollment)
        or len(feature_names) != query.shape[1]
        or not 1 <= length <= query.shape[0]
        or any(n < 1 or n > query.shape[0] for n in enrollment_lengths)
        or not np.isfinite(query).all()
        or not np.isfinite(enrollment).all()
    ):
        raise ValueError("Invalid query or genuine enrollment sequences for SHAP")

    channel_means = np.mean(
        [sample[:n].mean(axis=0) for sample, n in zip(enrollment, enrollment_lengths)],
        axis=0,
    )
    baseline = query.copy()
    baseline[:length] = channel_means

    def predict_masks(masks: np.ndarray) -> np.ndarray:
        masks = np.asarray(masks, dtype=np.float32)
        sequences = baseline[None, :, :] + masks[:, None, :] * (query - baseline)[None, :, :]
        predictions = np.asarray(predict(sequences), dtype=np.float64).reshape(-1)
        if predictions.shape != (len(masks),) or not np.isfinite(predictions).all():
            raise ValueError("SHAP prediction returned invalid confidence values")
        return predictions

    feature_count = len(feature_names)
    explainer = shap.KernelExplainer(predict_masks, np.zeros((1, feature_count)))
    values = np.asarray(
        explainer.shap_values(
            np.ones((1, feature_count)), nsamples=128, l1_reg=0, silent=True
        ),
        dtype=np.float64,
    ).reshape(-1)
    if values.shape != (feature_count,) or not np.isfinite(values).all():
        raise ValueError("SHAP returned invalid feature contributions")
    base_value = float(explainer.expected_value)
    output_value = float(predict_masks(np.ones((1, feature_count)))[0])
    if not np.isclose(base_value + values.sum(), output_value, atol=1e-6, rtol=0.0):
        raise ValueError("SHAP contributions do not reconstruct the explained confidence")
    return {
        "baseline_confidence": base_value,
        "explained_confidence": output_value,
        "contributions": [
            {"feature": feature_names[index], "shap_value": float(values[index])}
            for index in np.argsort(-np.abs(values))
        ],
    }
