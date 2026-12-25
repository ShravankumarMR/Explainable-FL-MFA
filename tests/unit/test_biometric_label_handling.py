from __future__ import annotations

import pandas as pd

from app.agents.biometric.mouse_authentication.config import MouseSequenceFeatureConfig
from app.agents.biometric.mouse_authentication.data import _resolve_session_label


def _session_frame(split: str, is_illegal: int | None) -> pd.DataFrame:
    return pd.DataFrame({"split": [split], "is_illegal": [is_illegal]})


def test_target_user_label_resolution_distinguishes_unknown_from_legal() -> None:
    assert _resolve_session_label(_session_frame("training", None), "u1", "u1") == 1
    assert _resolve_session_label(_session_frame("test", 0), "u1", "u1") == 1
    assert _resolve_session_label(_session_frame("test", 1), "u1", "u1") == 0
    assert _resolve_session_label(_session_frame("test", None), "u1", "u1") is None


def test_non_target_user_is_impostor_without_legality_label() -> None:
    assert _resolve_session_label(_session_frame("test", None), "u2", "u1") == 0


def test_legality_metadata_is_not_a_model_input_feature() -> None:
    feature_config = MouseSequenceFeatureConfig()
    assert "is_illegal" not in feature_config.all_features
    assert "is_illegal_known" not in feature_config.all_features
    assert "label_source" not in feature_config.all_features
    assert "label_status" not in feature_config.all_features
