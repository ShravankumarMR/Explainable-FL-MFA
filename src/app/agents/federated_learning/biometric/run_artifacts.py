from __future__ import annotations

import json
import logging
from pathlib import Path

_logger = logging.getLogger(__name__)


def latest_round(root: Path) -> int:
    summary_path = root / "federated_run_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(summary, dict) or not isinstance(summary.get("rounds"), list):
            raise ValueError(f"Invalid federated run summary: {summary_path}")
        history = summary["rounds"]
        if not history or any(
            not isinstance(entry, dict)
            or type(entry.get("round")) is not int
            or entry["round"] < 1
            for entry in history
        ):
            raise ValueError(f"Run summary has no valid completed rounds: {summary_path}")
        round_index = max(entry["round"] for entry in history)
        round_path = root / f"round_{round_index}"
        if not round_path.is_dir():
            raise FileNotFoundError(f"Recorded federated round is missing: {round_path}")
        return round_index

    rounds = [
        int(path.name[6:])
        for path in root.glob("round_*")
        if path.is_dir() and path.name[6:].isdigit()
    ]
    if not rounds:
        raise FileNotFoundError(f"No federated biometric rounds found under {root}")
    _logger.warning("No run summary at %s; selecting latest legacy round directory", summary_path)
    return max(rounds)
