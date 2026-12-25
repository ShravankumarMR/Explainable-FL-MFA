from __future__ import annotations

import numpy as np
import pytest

from app.agents.federated_learning.biometric.explainability import explain_feature_channels


def test_shap_explains_channel_contributions_against_genuine_baseline() -> None:
    query = np.array([[3.0, 5.0], [3.0, 5.0], [99.0, 99.0]], dtype=np.float32)
    enrollment = np.array([[[1.0, 2.0], [1.0, 2.0], [0.0, 0.0]]], dtype=np.float32)

    def predict(sequences: np.ndarray) -> np.ndarray:
        return (sequences[:, :2, 0].mean(axis=1) + 2 * sequences[:, :2, 1].mean(axis=1)) / 20

    result = explain_feature_channels(
        query=query,
        length=2,
        enrollment=enrollment,
        enrollment_lengths=[2],
        feature_names=("timing", "movement"),
        predict=predict,
    )
    contributions = {item["feature"]: item["shap_value"] for item in result["contributions"]}
    assert result["baseline_confidence"] == pytest.approx(0.25)
    assert result["explained_confidence"] == pytest.approx(0.65)
    assert contributions == pytest.approx({"timing": 0.1, "movement": 0.3})


def test_shap_rejects_empty_enrollment() -> None:
    with pytest.raises(ValueError, match="enrollment"):
        explain_feature_channels(
            query=np.zeros((2, 2)),
            length=2,
            enrollment=np.empty((0, 2, 2)),
            enrollment_lengths=[],
            feature_names=("a", "b"),
            predict=lambda samples: np.zeros(len(samples)),
        )
