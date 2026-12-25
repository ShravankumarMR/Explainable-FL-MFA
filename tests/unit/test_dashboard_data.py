from __future__ import annotations

import pytest

from app.ui import biometric_fl_page
from app.ui import dashboard_data


def test_biometric_result_displays_score_and_threshold_with_sufficient_precision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rendered: list[str] = []
    monkeypatch.setattr(biometric_fl_page.st, "markdown", lambda text, **_: rendered.append(text))
    monkeypatch.setattr(biometric_fl_page.st, "json", lambda _: None)
    biometric_fl_page._render_result(
        {
            "decision": "Authenticated",
            "score": 0.999995,
            "confidence_score": 0.222,
            "threshold": 0.999990,
            "confidence_margin": 0.000005,
            "model_type": "siamese_tcn",
            "round": 3,
            "initialization_type": "random",
            "bank_name": "bank_a",
            "user_id": "user21",
            "session_id": "session",
            "event_count": 100,
            "confidence_calibration": "identity",
            "model_path": "model.pt",
            "session_quality": 1.0,
            "quality_reasons": [],
            "policy_action": "allow",
        },
        "Random",
    )
    assert "0.999995000" in rendered[0]
    assert "0.999990000" in rendered[0]
    assert "+0.000005000" in rendered[0]


def test_biometric_verification_rescores_after_artifact_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def fake_score(**_: object) -> dict[str, int]:
        calls.append(len(calls) + 1)
        return {"round": calls[-1]}

    monkeypatch.setattr(biometric_fl_page, "score_sample", fake_score)
    args = ("bank_a", "central", "siamese_tcn", "user21", "session", "run")
    assert biometric_fl_page._score(*args)["round"] == 1
    assert biometric_fl_page._score(*args)["round"] == 2


def test_biometric_result_warns_on_legacy_and_local_model_thresholds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(biometric_fl_page.st, "markdown", lambda *args, **kwargs: None)
    monkeypatch.setattr(biometric_fl_page.st, "json", lambda _: None)
    monkeypatch.setattr(biometric_fl_page.st, "warning", warnings.append)
    biometric_fl_page._render_result(
        {
            "decision": "Authenticated", "score": 1.0, "confidence_score": 0.5,
            "threshold": 0.9, "confidence_margin": 0.1, "model_type": "siamese_tcn",
            "round": 1, "initialization_type": "random", "bank_name": "bank_a",
            "user_id": "user", "session_id": "session", "event_count": 8,
            "confidence_calibration": "identity", "model_path": "model.pt",
            "preprocessing": "legacy_enrollment_scaler", "model_scope": "bank_a",
            "session_quality": 1.0, "quality_reasons": [], "policy_action": "allow",
        },
        "Random",
    )
    assert len(warnings) == 2
    assert "preprocessing differs" in warnings[0]
    assert "central model" in warnings[1]


@pytest.mark.parametrize(
    ("confidence", "quality_reasons", "failed_mfa", "expected"),
    [
        (0.499, [], False, "block"),
        (0.5, [], False, "trigger_mfa"),
        (0.899, [], False, "trigger_mfa"),
        (0.9, [], False, "allow"),
        (0.1, ["too_few_events"], False, "manual_review"),
        (0.95, ["too_few_events"], True, "block"),
    ],
)
def test_demo_recommendation_bands_and_overrides(
    confidence: float, quality_reasons: list[str], failed_mfa: bool, expected: str,
) -> None:
    action, _ = biometric_fl_page._demo_recommendation(
        confidence, quality_reasons, failed_mfa, 0.5, 0.9
    )
    assert action == expected


def test_demo_recommendation_rejects_invalid_values() -> None:
    with pytest.raises(ValueError):
        biometric_fl_page._demo_recommendation(float("nan"), [], False, 0.5, 0.9)
    with pytest.raises(ValueError):
        biometric_fl_page._demo_recommendation(0.8, [], False, 0.9, 0.5)


def test_simulated_quality_review_and_failed_mfa_precedence() -> None:
    action, reason = biometric_fl_page._demo_recommendation(
        0.95, [], False, 0.5, 0.9, simulated_low_quality=True
    )
    assert action == "manual_review"
    assert "simulated" in reason
    action, _ = biometric_fl_page._demo_recommendation(
        0.95, [], True, 0.5, 0.9, simulated_low_quality=True
    )
    assert action == "block"


def test_result_renders_demo_action_and_requested_shap(monkeypatch: pytest.MonkeyPatch) -> None:
    rendered: list[str] = []
    tables: list[object] = []
    monkeypatch.setattr(biometric_fl_page.st, "markdown", lambda text, **_: rendered.append(text))
    monkeypatch.setattr(biometric_fl_page.st, "caption", lambda *_: None)
    monkeypatch.setattr(biometric_fl_page.st, "write", lambda *_: None)
    monkeypatch.setattr(biometric_fl_page.st, "json", lambda *_: None)
    monkeypatch.setattr(
        biometric_fl_page.st, "dataframe", lambda table, **_: tables.append(table)
    )
    biometric_fl_page._render_result(
        {
            "decision": "Authenticated", "score": 0.99, "confidence_score": 0.8,
            "threshold": 0.9, "confidence_margin": 0.09, "model_type": "siamese_tcn",
            "round": 3, "initialization_type": "random", "bank_name": "bank_a",
            "user_id": "user", "session_id": "session", "event_count": 100,
            "confidence_calibration": "platt_logistic", "model_path": "model.pt",
            "session_quality": 1.0, "quality_reasons": [], "policy_action": "allow",
            "shap_explanation": {
                "baseline_confidence": 0.7,
                "explained_confidence": 0.8,
                "contributions": [{"feature": "dt", "shap_value": 0.1}],
            },
        },
        "Random",
    )
    assert any("`trigger_mfa`" in text for text in rendered)
    assert any("SHAP" in text for text in rendered)
    assert tables == [[{"Feature": "dt", "SHAP contribution": "+0.100000000000"}]]


def test_available_bank_labels_defaults_to_global_first() -> None:
    assert dashboard_data.available_bank_labels() == ["Global", "BankA", "BankB"]


def test_dataset_assets_for_bank_uses_mouse_bank_paths() -> None:
    assets = dashboard_data.dataset_assets_for_bank("Mouse Dynamics", "bank_a")

    assert assets.primary_processed_file is not None
    assert assets.primary_processed_file.name == "mouse_events_session_summary.csv"
    assert "federated_data" in str(assets.primary_processed_file)
    assert "bank_a" in str(assets.primary_processed_file)
    assert assets.eda_summary_report.name == "EDA_SUMMARY_REPORT.txt"


def test_dataset_assets_for_bank_uses_fraud_bank_split_paths() -> None:
    assets = dashboard_data.dataset_assets_for_bank("IEEE-CIS Fraud", "bank_b")

    assert assets.primary_processed_file is not None
    assert assets.primary_processed_file.name == "train_processed.csv"
    assert "federated_data" in str(assets.primary_processed_file)
    assert "bank_b" in str(assets.primary_processed_file)
    assert assets.eda_summary_report.name == "bank_split_summary.json"
    assert [path.name for path in assets.eda_tables] == ["train_processed.csv", "test_processed.csv"]