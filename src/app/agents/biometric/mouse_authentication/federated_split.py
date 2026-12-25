from __future__ import annotations

from argparse import ArgumentParser, Namespace
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.agents.biometric.mouse_authentication.paths import find_project_root


@dataclass(frozen=True)
class UserStats:
    user_id: str
    session_count: int
    event_count: int
    illegal_session_count: int


@dataclass
class _BankAccumulator:
    users: list[str]
    session_count: int = 0
    event_count: int = 0
    illegal_session_count: int = 0


def _parse_args(argv: list[str] | None) -> Namespace:
    parser = ArgumentParser(description="Split mouse users into bank_a and bank_b without overlap")
    parser.add_argument(
        "--events-path",
        default="data/processed/mouse_dynamics/mouse_events.csv",
        help="Global mouse events path",
    )
    parser.add_argument(
        "--sessions-path",
        default="data/processed/mouse_dynamics/mouse_events_session_summary.csv",
        help="Global mouse session summary path",
    )
    parser.add_argument(
        "--output-root",
        default="data/processed/mouse_dynamics/federated_data",
        help="Root folder where bank_a and bank_b folders will be written",
    )
    parser.add_argument(
        "--summary-path",
        default="data/processed/mouse_dynamics/federated_split_summary.json",
        help="JSON output with split details and balance statistics",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split seed")
    return parser.parse_args(argv)


def _resolve_path(project_root: Path, path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path.resolve()
    return (project_root / path).resolve()


def _build_user_stats(events: pd.DataFrame, sessions: pd.DataFrame) -> list[UserStats]:
    events_user = events.groupby("user_id", as_index=False).agg(event_count=("session_id", "size"))
    sessions_user = sessions.groupby("user_id", as_index=False).agg(
        session_count=("session_id", "size"),
        illegal_session_count=("is_illegal", lambda s: int(pd.to_numeric(s, errors="coerce").fillna(0).sum())),
    )
    merged = sessions_user.merge(events_user, on="user_id", how="left")
    merged["event_count"] = merged["event_count"].fillna(0).astype(int)

    stats: list[UserStats] = []
    for row in merged.to_dict(orient="records"):
        stats.append(
            UserStats(
                user_id=str(row["user_id"]),
                session_count=int(row["session_count"]),
                event_count=int(row["event_count"]),
                illegal_session_count=int(row["illegal_session_count"]),
            )
        )
    return stats


def _balance_score(bank_a: _BankAccumulator, bank_b: _BankAccumulator) -> tuple[float, float, float]:
    user_gap = abs(len(bank_a.users) - len(bank_b.users))
    session_gap = abs(bank_a.session_count - bank_b.session_count)

    a_ratio = bank_a.illegal_session_count / max(bank_a.session_count, 1)
    b_ratio = bank_b.illegal_session_count / max(bank_b.session_count, 1)
    label_gap = abs(a_ratio - b_ratio)
    return (float(user_gap), float(session_gap), float(label_gap))


def _assign_users_balanced(user_stats: list[UserStats], seed: int) -> tuple[list[str], list[str]]:
    rng = np.random.default_rng(seed)
    shuffled = user_stats.copy()
    rng.shuffle(shuffled)
    shuffled.sort(key=lambda item: (item.session_count, item.event_count), reverse=True)

    bank_a = _BankAccumulator(users=[])
    bank_b = _BankAccumulator(users=[])

    for user in shuffled:
        candidate_a = _BankAccumulator(
            users=[*bank_a.users, user.user_id],
            session_count=bank_a.session_count + user.session_count,
            event_count=bank_a.event_count + user.event_count,
            illegal_session_count=bank_a.illegal_session_count + user.illegal_session_count,
        )
        score_a = _balance_score(candidate_a, bank_b)

        candidate_b = _BankAccumulator(
            users=[*bank_b.users, user.user_id],
            session_count=bank_b.session_count + user.session_count,
            event_count=bank_b.event_count + user.event_count,
            illegal_session_count=bank_b.illegal_session_count + user.illegal_session_count,
        )
        score_b = _balance_score(bank_a, candidate_b)

        if score_a <= score_b:
            bank_a = candidate_a
        else:
            bank_b = candidate_b

    return sorted(bank_a.users), sorted(bank_b.users)


def _materialize_bank_data(
    *,
    events: pd.DataFrame,
    sessions: pd.DataFrame,
    bank_name: str,
    user_ids: list[str],
    output_root: Path,
) -> dict[str, Any]:
    output_dir = (output_root / bank_name).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    user_filter = set(user_ids)
    bank_events = events[events["user_id"].astype(str).isin(user_filter)].copy()
    bank_sessions = sessions[sessions["user_id"].astype(str).isin(user_filter)].copy()

    bank_events["bank_name"] = bank_name
    bank_sessions["bank_name"] = bank_name

    events_path = output_dir / "mouse_events.csv"
    sessions_path = output_dir / "mouse_events_session_summary.csv"
    bank_events.to_csv(events_path, index=False)
    bank_sessions.to_csv(sessions_path, index=False)

    illegal_sessions = int(pd.to_numeric(bank_sessions.get("is_illegal", 0), errors="coerce").fillna(0).sum())
    return {
        "bank_name": bank_name,
        "users": user_ids,
        "user_count": len(user_ids),
        "session_count": int(len(bank_sessions)),
        "event_count": int(len(bank_events)),
        "illegal_session_count": illegal_sessions,
        "illegal_session_ratio": (illegal_sessions / max(len(bank_sessions), 1)),
        "events_path": str(events_path),
        "sessions_path": str(sessions_path),
    }


def split_users_into_banks(
    *,
    events_path: Path,
    sessions_path: Path,
    output_root: Path,
    summary_path: Path,
    seed: int,
) -> dict[str, Any]:
    events = pd.read_csv(events_path)
    sessions = pd.read_csv(sessions_path)

    required_events = {"user_id", "session_id"}
    required_sessions = {"user_id", "session_id"}
    missing_events = sorted(required_events - set(events.columns))
    missing_sessions = sorted(required_sessions - set(sessions.columns))
    if missing_events:
        raise ValueError(f"Events frame missing required columns: {missing_events}")
    if missing_sessions:
        raise ValueError(f"Sessions frame missing required columns: {missing_sessions}")

    events["user_id"] = events["user_id"].astype(str)
    sessions["user_id"] = sessions["user_id"].astype(str)

    user_stats = _build_user_stats(events, sessions)
    if len(user_stats) < 2:
        raise ValueError("Need at least two users to construct bank_a and bank_b")

    bank_a_users, bank_b_users = _assign_users_balanced(user_stats, seed=seed)
    overlap = sorted(set(bank_a_users).intersection(bank_b_users))
    if overlap:
        raise RuntimeError(f"User overlap detected across banks: {overlap}")

    output_root.mkdir(parents=True, exist_ok=True)
    bank_a_info = _materialize_bank_data(
        events=events,
        sessions=sessions,
        bank_name="bank_a",
        user_ids=bank_a_users,
        output_root=output_root,
    )
    bank_b_info = _materialize_bank_data(
        events=events,
        sessions=sessions,
        bank_name="bank_b",
        user_ids=bank_b_users,
        output_root=output_root,
    )

    all_users = sorted(events["user_id"].unique().tolist())
    user_to_bank = {user_id: "bank_a" for user_id in bank_a_users}
    user_to_bank.update({user_id: "bank_b" for user_id in bank_b_users})

    summary = {
        "seed": int(seed),
        "source": {
            "events_path": str(events_path),
            "sessions_path": str(sessions_path),
        },
        "totals": {
            "users": len(all_users),
            "sessions": int(len(sessions)),
            "events": int(len(events)),
        },
        "banks": {
            "bank_a": bank_a_info,
            "bank_b": bank_b_info,
        },
        "constraints": {
            "user_overlap": overlap,
            "exclusive_assignment": len(overlap) == 0,
        },
        "user_to_bank": user_to_bank,
    }

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    project_root = find_project_root(Path(__file__))

    events_path = _resolve_path(project_root, args.events_path)
    sessions_path = _resolve_path(project_root, args.sessions_path)
    output_root = _resolve_path(project_root, args.output_root)
    summary_path = _resolve_path(project_root, args.summary_path)

    summary = split_users_into_banks(
        events_path=events_path,
        sessions_path=sessions_path,
        output_root=output_root,
        summary_path=summary_path,
        seed=int(args.seed),
    )

    print("Federated user split complete")
    print(f"bank_a users={summary['banks']['bank_a']['user_count']} sessions={summary['banks']['bank_a']['session_count']}")
    print(f"bank_b users={summary['banks']['bank_b']['user_count']} sessions={summary['banks']['bank_b']['session_count']}")
    print(f"summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
