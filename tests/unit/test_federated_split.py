from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.agents.biometric.mouse_authentication.federated_split import split_users_into_banks


def _build_synthetic_events() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    users = ["u1", "u2", "u3", "u4"]
    for user_index, user_id in enumerate(users):
        for session_idx in range(3):
            split = "training" if session_idx < 2 else "test"
            session_id = f"{user_id}_s{session_idx}"
            for event_idx in range(5 + user_index):
                rows.append(
                    {
                        "split": split,
                        "user_id": user_id,
                        "session_id": session_id,
                        "record_timestamp": float(event_idx),
                        "x": float(event_idx),
                        "y": float(event_idx),
                        "dx": 0.0,
                        "dy": 0.0,
                        "dt": 0.1,
                        "distance": 0.0,
                        "speed": 0.0,
                        "button_event": 0,
                        "drag_event": 0,
                        "pressed_event": 0,
                        "released_event": 0,
                        "is_illegal": 1 if split == "test" and user_index % 2 else 0,
                    }
                )
    return pd.DataFrame(rows)


def _build_synthetic_sessions(events: pd.DataFrame) -> pd.DataFrame:
    return (
        events.groupby(["split", "user_id", "session_id"], as_index=False)
        .agg(
            n_events=("session_id", "size"),
            duration=("record_timestamp", lambda s: float(s.max() - s.min())),
            total_distance=("distance", "sum"),
            mean_speed=("speed", "mean"),
            drag_ratio=("drag_event", "mean"),
            button_event_ratio=("button_event", "mean"),
            is_illegal=("is_illegal", "max"),
        )
    )


def test_split_users_into_banks_enforces_exclusive_user_assignment(tmp_path: Path) -> None:
    events = _build_synthetic_events()
    sessions = _build_synthetic_sessions(events)

    events_path = tmp_path / "mouse_events.csv"
    sessions_path = tmp_path / "mouse_events_session_summary.csv"
    output_root = tmp_path / "federated_data"
    summary_path = tmp_path / "federated_split_summary.json"

    events.to_csv(events_path, index=False)
    sessions.to_csv(sessions_path, index=False)

    summary = split_users_into_banks(
        events_path=events_path,
        sessions_path=sessions_path,
        output_root=output_root,
        summary_path=summary_path,
        seed=7,
    )

    bank_a_users = set(summary["banks"]["bank_a"]["users"])
    bank_b_users = set(summary["banks"]["bank_b"]["users"])

    assert bank_a_users
    assert bank_b_users
    assert bank_a_users.isdisjoint(bank_b_users)
    assert summary["constraints"]["exclusive_assignment"] is True

    assert (output_root / "bank_a" / "mouse_events.csv").exists()
    assert (output_root / "bank_b" / "mouse_events.csv").exists()
    assert summary_path.exists()

    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["constraints"]["user_overlap"] == []
