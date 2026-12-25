from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BANK_CHOICES: tuple[str, ...] = ("global", "bank_a", "bank_b")


@dataclass(frozen=True)
class BankPaths:
    bank_name: str
    project_root: Path
    data_root: Path
    output_root: Path
    events_path: Path
    session_summary_path: Path
    bank_data_dir: Path
    bank_output_dir: Path
    checkpoints_dir: Path
    metrics_dir: Path
    logs_dir: Path
    figures_dir: Path

    @property
    def BANK_NAME(self) -> str:
        return self.bank_name

    @property
    def BANK_DATA_DIR(self) -> Path:
        return self.bank_data_dir

    @property
    def BANK_OUTPUT_DIR(self) -> Path:
        return self.bank_output_dir


def find_project_root(start: Path | None = None) -> Path:
    current = (start or Path(__file__)).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise FileNotFoundError("Unable to locate project root containing pyproject.toml")


def normalize_bank_name(bank_name: str | None) -> str:
    normalized = (bank_name or "global").strip().lower()
    if normalized not in BANK_CHOICES:
        raise ValueError(f"Unsupported bank '{bank_name}'. Expected one of: {BANK_CHOICES}")
    return normalized


def resolve_bank_paths(
    *,
    bank_name: str | None = None,
    project_root: Path | None = None,
    data_root: Path | None = None,
    output_root: Path | None = None,
) -> BankPaths:
    root = project_root or find_project_root(Path(__file__))
    normalized_bank = normalize_bank_name(bank_name)

    resolved_data_root = (data_root or (root / "data" / "processed" / "mouse_dynamics")).resolve()
    resolved_output_root = (output_root or (root / "outputs")).resolve()

    if normalized_bank == "global":
        events_path = (resolved_data_root / "mouse_events.csv").resolve()
        session_summary_path = (resolved_data_root / "mouse_events_session_summary.csv").resolve()
        bank_data_dir = resolved_data_root
    else:
        bank_data_dir = (resolved_data_root / "federated_data" / normalized_bank).resolve()
        events_path = (bank_data_dir / "mouse_events.csv").resolve()
        session_summary_path = (bank_data_dir / "mouse_events_session_summary.csv").resolve()

    bank_output_dir = (resolved_output_root / normalized_bank).resolve()
    checkpoints_dir = (bank_output_dir / "checkpoints").resolve()
    metrics_dir = (bank_output_dir / "metrics").resolve()
    logs_dir = (bank_output_dir / "logs").resolve()
    figures_dir = (bank_output_dir / "figures").resolve()

    return BankPaths(
        bank_name=normalized_bank,
        project_root=root,
        data_root=resolved_data_root,
        output_root=resolved_output_root,
        events_path=events_path,
        session_summary_path=session_summary_path,
        bank_data_dir=bank_data_dir,
        bank_output_dir=bank_output_dir,
        checkpoints_dir=checkpoints_dir,
        metrics_dir=metrics_dir,
        logs_dir=logs_dir,
        figures_dir=figures_dir,
    )
