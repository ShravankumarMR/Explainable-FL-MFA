from __future__ import annotations

from app.agents.biometric.mouse_authentication.paths import resolve_bank_paths


def test_resolve_bank_paths_global() -> None:
    paths = resolve_bank_paths(bank_name="global")
    assert paths.BANK_NAME == "global"
    assert paths.events_path.name == "mouse_events.csv"
    assert paths.session_summary_path.name == "mouse_events_session_summary.csv"


def test_resolve_bank_paths_bank_a() -> None:
    paths = resolve_bank_paths(bank_name="bank_a")
    assert paths.BANK_NAME == "bank_a"
    assert "federated_data" in str(paths.BANK_DATA_DIR)
    assert paths.BANK_DATA_DIR.name == "bank_a"
    assert paths.BANK_OUTPUT_DIR.name == "bank_a"
    assert paths.checkpoints_dir.name == "checkpoints"
    assert paths.metrics_dir.name == "metrics"
