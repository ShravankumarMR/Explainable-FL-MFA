from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from app.agents.federated_learning.biometric.inference_service import BiometricSample
from app.ui import matched_comparison_page as page


def _result() -> dict:
    policies = {
        "similarity_only": {"action": "allow", "reason": "all_applicable_thresholds_met"},
        "independent_anomaly": {
            "action": "trigger_mfa", "reason": "independent_anomaly_above_validation_threshold",
        },
        "independent_three_signal": {
            "action": "manual_review", "reason": "quality_below_validation_cutoff",
        },
    }
    comparison = {
        condition: {
            "raw_score": score, "confidence_score": 0.6,
            "confidence_calibration": "platt_logistic", "model_threshold": 0.7,
            "policy_actions": policies,
        }
        for condition, score in (("global", 0.75), ("blend", 0.8), ("finetune", 0.85))
    }
    return {
        "anomaly_score": 0.12, "anomaly_threshold": 0.1, "quality_score": 1.0,
        "quality_cutoff": 20, "event_count": 40,
        "warnings": ["Legacy provenance is unverified."],
        "condition_comparison": comparison,
    }


class FakeStreamlit:
    def __init__(self) -> None:
        self.session_state: dict[str, object] = {}
        self.selections: dict[str, object] = {}
        self.run = True
        self.metrics: dict[str, str] = {}
        self.messages: list[str] = []

    def __enter__(self) -> FakeStreamlit:
        return self

    def __exit__(self, *_: object) -> None:
        pass

    def subheader(self, *_: object, **__: object) -> None:
        pass

    def caption(self, text: str, **_: object) -> None:
        self.messages.append(text)

    def warning(self, text: str, **_: object) -> None:
        self.messages.append(text)

    def info(self, text: str, **_: object) -> None:
        self.messages.append(text)

    def error(self, text: str, **_: object) -> None:
        self.messages.append(text)

    def markdown(self, text: str, **_: object) -> None:
        self.messages.append(text)

    def write(self, text: str, **_: object) -> None:
        self.messages.append(text)

    def metric(self, label: str, value: str, **_: object) -> None:
        self.metrics[label] = value

    def columns(self, count: int) -> list[FakeStreamlit]:
        return [self] * count

    def expander(self, *_: object, **__: object) -> FakeStreamlit:
        return self

    def spinner(self, *_: object, **__: object) -> FakeStreamlit:
        return self

    def text_input(self, _: str, *, value: str, **__: object) -> str:
        return value

    def selectbox(self, label: str, options: list, *, index: int = 0, **_: object) -> object:
        return self.selections.get(label, options[index])

    def button(self, *_: object, **__: object) -> bool:
        return self.run

    def checkbox(self, *_: object, **__: object) -> bool:
        return False


def test_comparison_preserves_session_across_conditions_and_policy_switches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    run_root, private_root = tmp_path / "run", tmp_path / "private"
    run_root.mkdir()
    (run_root / "federated_run_summary.json").write_text(json.dumps({
        "config": {"model_type": "siamese_tcn", "bank_a_target_user_id": "target"}
    }))
    result_path = tmp_path / "result.json"
    result_path.write_text('{"round": 1}')
    fake = FakeStreamlit()
    monkeypatch.setattr(page, "st", fake)
    monkeypatch.setattr(page, "find_project_root", lambda _: tmp_path)
    monkeypatch.setattr(page, "_demo_paths", lambda _: (str(run_root), str(result_path), str(private_root)))
    monkeypatch.setattr(page, "_fingerprint", lambda _: (("artifact", 1, 1),))
    monkeypatch.setattr(page, "resolve_bank_paths", lambda **_: SimpleNamespace(events_path=tmp_path / "events"))
    calls: list[dict] = []

    def score(**kwargs: object) -> dict:
        calls.append(kwargs)
        return _result()

    monkeypatch.setattr(page, "score_matched_session", score)
    samples = [
        BiometricSample("bank_a", "target", "session", "test", 40),
        BiometricSample("bank_a", "other", "other-session", "test", 50),
    ]
    page.render_matched_comparison("bank_a", lambda _: samples)
    assert len(calls) == 1
    assert fake.metrics["Independent anomaly"] == "0.120000000"
    assert fake.metrics["Recommendation"] == "Allow"
    assert any("unverified" in message for message in fake.messages)
    fake.run = False
    fake.selections["Policy condition"] = "independent_anomaly"
    page.render_matched_comparison("bank_a", lambda _: samples)
    assert len(calls) == 1
    assert fake.metrics["Recommendation"] == "Trigger MFA"
    fake.selections["Policy condition"] = "independent_three_signal"
    page.render_matched_comparison("bank_a", lambda _: samples)
    assert len(calls) == 1
    assert fake.metrics["Recommendation"] == "Manual review"
    fake.selections["Model condition"] = "blend"
    page.render_matched_comparison("bank_a", lambda _: samples)
    assert len(calls) == 1
    assert fake.metrics["Raw authentication score"] == "0.800000000"
    fake.selections["Session owner"] = "other"
    page.render_matched_comparison("bank_a", lambda _: samples)
    assert len(calls) == 1
    assert "Run the comparison for this session and artifact selection." in fake.messages
    fake.run = True
    page.render_matched_comparison("bank_a", lambda _: samples)
    assert calls[-1]["target_user_id"] == "target"
    assert calls[-1]["sample_user_id"] == "other"
    assert calls[-1]["session_id"] == "other-session"


def test_comparison_rejects_source_architecture_mismatch(tmp_path: Path) -> None:
    (tmp_path / "federated_run_summary.json").write_text(json.dumps({
        "config": {"model_type": "siamese_tcn", "bank_a_target_user_id": "target"}
    }))
    with pytest.raises(ValueError, match="architecture"):
        page._target(tmp_path, "bank_a", "bilstm_cnn")


def test_comparison_fingerprint_detects_changes_and_missing_files(tmp_path: Path) -> None:
    artifact = tmp_path / "model.pt"
    artifact.write_bytes(b"old")
    before = page._fingerprint((artifact,))
    artifact.write_bytes(b"new model")
    assert page._fingerprint((artifact,)) != before
    with pytest.raises(FileNotFoundError):
        page._fingerprint((tmp_path / "missing.pt",))


def test_streamlit_comparison_policy_switch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "federated_run_summary.json").write_text(json.dumps({
        "config": {"model_type": "siamese_tcn", "bank_a_target_user_id": "target"}
    }))
    (tmp_path / "result.json").write_text('{"round": 1}')
    monkeypatch.setattr(page, "find_project_root", lambda _: tmp_path)
    monkeypatch.setattr(page, "_demo_paths", lambda _: ("run", "result.json", "private"))
    monkeypatch.setattr(page, "_fingerprint", lambda _: (("artifact", 1, 1),))
    monkeypatch.setattr(page, "resolve_bank_paths", lambda **_: SimpleNamespace(events_path=tmp_path / "events"))
    calls: list[dict] = []

    def score(**kwargs: object) -> dict:
        calls.append(kwargs)
        return _result()

    monkeypatch.setattr(page, "score_matched_session", score)
    app = AppTest.from_string("""
from app.ui import matched_comparison_page as page
from app.agents.federated_learning.biometric.inference_service import BiometricSample
page.render_matched_comparison("bank_a", lambda bank: [
    BiometricSample(bank, "target", "session", "training", 40)
])
""").run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[3].value == "Allow"
    next(widget for widget in app.selectbox if widget.label == "Policy condition").select(
        "independent_anomaly"
    ).run()
    assert not app.exception
    assert app.metric[3].value == "Trigger MFA"
    assert len(calls) == 1


def test_presentation_examples_switch_session_and_require_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.ui import biometric_presentation as presentation

    run_root = tmp_path / "run"
    run_root.mkdir()
    (run_root / "federated_run_summary.json").write_text(json.dumps({
        "config": {"model_type": "siamese_tcn", "bank_a_target_user_id": "target"}
    }))
    (tmp_path / "result.json").write_text('{"round": 1}')
    monkeypatch.setattr(page, "find_project_root", lambda _: tmp_path)
    monkeypatch.setattr(page, "_demo_paths", lambda _: ("run", "result.json", "private"))
    monkeypatch.setattr(page, "_fingerprint", lambda _: (("artifact", 1, 1),))
    monkeypatch.setattr(page, "resolve_bank_paths", lambda **_: SimpleNamespace(events_path=tmp_path / "events"))
    monkeypatch.setattr(
        presentation, "evidence_status",
        lambda *_: presentation.EvidenceStatus(3, "validation", "Validated set."),
    )
    calls: list[dict] = []
    monkeypatch.setattr(
        page, "score_matched_session",
        lambda **kwargs: calls.append(kwargs) or _result(),
    )
    app = AppTest.from_string("""
from app.ui import matched_comparison_page as page
from app.agents.federated_learning.biometric.inference_service import BiometricSample
page.render_matched_comparison("bank_a", lambda bank: [
    BiometricSample(bank, "target", "enrolled", "training", 40),
    BiometricSample(bank, "other", "different", "training", 50),
    BiometricSample(bank, "target", "heldout", "test", 40),
])
""").run()
    next(widget for widget in app.checkbox if widget.label == "Presentation mode").check().run()
    assert not app.exception
    assert next(item for item in app.metric if item.label == "Calibration").value == "Not checked"
    assert next(item for item in app.metric if item.label == "Completed seeds").value == "3"
    example = next(widget for widget in app.selectbox if widget.label == "Curated demonstration session")
    example.select("Different owner — training example").run()
    next(button for button in app.button if button.label == "Use demonstration example").click().run()
    assert not app.exception
    assert next(widget for widget in app.selectbox if widget.label == "Session owner").value == "other"
    next(button for button in app.button if button.label == "Run / refresh novelty comparison").click().run()
    assert not app.exception
    assert calls[-1]["session_id"] == "different"
    assert next(item for item in app.metric if item.label == "Calibration").value == "Validation / Platt"
    next(widget for widget in app.selectbox if widget.label == "Policy condition").select(
        "independent_anomaly"
    ).run()
    assert len(calls) == 1
    assert next(widget for widget in app.selectbox if widget.label == "Session owner").value == "other"
    example = next(widget for widget in app.selectbox if widget.label == "Curated demonstration session")
    example.select("Enrolled owner — training example").run()
    next(button for button in app.button if button.label == "Use demonstration example").click().run()
    assert next(item for item in app.metric if item.label == "Calibration").value == "Not checked"
    assert len(calls) == 1
    (tmp_path / "result.json").write_text("not valid json")
    app.run()
    assert next(item for item in app.metric if item.label == "Comparison artifacts").value == "Unavailable"
    assert any("Comparison artifacts:" in warning.value for warning in app.warning)
