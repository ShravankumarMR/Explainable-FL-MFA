from __future__ import annotations

from argparse import ArgumentParser, Namespace
from pathlib import Path

import pandas as pd

from app.agents.biometric.mouse_authentication.paths import resolve_bank_paths


def _parse_args(argv: list[str] | None) -> Namespace:
    parser = ArgumentParser(description="Run parameterized mouse dynamics EDA for global/bank data")
    parser.add_argument("--bank", choices=["global", "bank_a", "bank_b"], default="global")
    parser.add_argument("--events-path", default=None, help="Optional override for events csv")
    parser.add_argument("--sessions-path", default=None, help="Optional override for session summary csv")
    parser.add_argument("--output-root", default="outputs/eda", help="Base output folder")
    return parser.parse_args(argv)


def _resolve_path(root: Path, maybe_relative: str | None, fallback: Path) -> Path:
    if not maybe_relative:
        return fallback
    path = Path(maybe_relative)
    if path.is_absolute():
        return path.resolve()
    return (root / path).resolve()


def _build_report(events: pd.DataFrame, sessions: pd.DataFrame, *, bank_name: str) -> str:
    illegal_sessions = int(pd.to_numeric(sessions.get("is_illegal", 0), errors="coerce").fillna(0).sum())
    illegal_ratio = illegal_sessions / max(len(sessions), 1)
    return "\n".join(
        [
            "MOUSE DYNAMICS EDA SUMMARY REPORT",
            "=" * 72,
            f"Bank: {bank_name}",
            "",
            "DATASET OVERVIEW",
            f"- Total events: {len(events):,}",
            f"- Total sessions: {len(sessions):,}",
            f"- Total users: {events['user_id'].astype(str).nunique():,}",
            "",
            "SESSION STATISTICS",
            f"- Mean events/session: {sessions['n_events'].mean():.2f}",
            f"- Mean duration: {sessions['duration'].mean():.2f}",
            f"- Mean speed: {sessions['mean_speed'].mean():.2f}",
            f"- Mean drag ratio: {sessions['drag_ratio'].mean():.4f}",
            f"- Illegal session count: {illegal_sessions}",
            f"- Illegal session ratio: {illegal_ratio:.6f}",
        ]
    )


def run_mouse_eda(
    *,
    bank_name: str,
    events_path: Path,
    sessions_path: Path,
    output_dir: Path,
) -> Path:
    events = pd.read_csv(events_path)
    sessions = pd.read_csv(sessions_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    events.to_csv(tables_dir / "mouse_events_enriched.csv", index=False)
    sessions.to_csv(tables_dir / "mouse_sessions_enriched.csv", index=False)

    report = _build_report(events, sessions, bank_name=bank_name)
    report_path = output_dir / "EDA_SUMMARY_REPORT.txt"
    report_path.write_text(report, encoding="utf-8")
    return report_path


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    bank_paths = resolve_bank_paths(bank_name=args.bank)

    events_path = _resolve_path(bank_paths.project_root, args.events_path, bank_paths.events_path)
    sessions_path = _resolve_path(bank_paths.project_root, args.sessions_path, bank_paths.session_summary_path)

    output_root_path = _resolve_path(
        bank_paths.project_root,
        args.output_root,
        bank_paths.project_root / "outputs" / "eda",
    )
    output_dir = (output_root_path / bank_paths.bank_name).resolve()

    report_path = run_mouse_eda(
        bank_name=bank_paths.bank_name,
        events_path=events_path,
        sessions_path=sessions_path,
        output_dir=output_dir,
    )

    print(f"EDA completed for bank={bank_paths.bank_name}")
    print(f"events={events_path}")
    print(f"sessions={sessions_path}")
    print(f"report={report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
