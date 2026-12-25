from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[3]
BANK_CHOICES: tuple[str, ...] = ("global", "bank_a", "bank_b")
BANK_LABEL_TO_NAME: dict[str, str] = {
    "Global": "global",
    "BankA": "bank_a",
    "BankB": "bank_b",
}
BANK_NAME_TO_LABEL: dict[str, str] = {value: key for key, value in BANK_LABEL_TO_NAME.items()}


@dataclass(frozen=True)
class DatasetAssets:
    name: str
    processed_dir: Path
    primary_processed_file: Path | None
    eda_tables: list[Path]
    eda_summary_report: Path


IEEE_ASSETS = DatasetAssets(
    name="IEEE-CIS Fraud",
    processed_dir=ROOT_DIR / "data" / "processed" / "ieee_cis_fraud",
    primary_processed_file=ROOT_DIR / "data" / "processed" / "ieee_cis_fraud" / "train_processed.csv",
    eda_summary_report=ROOT_DIR / "notebooks" / "eda_outputs" / "IEEE_CIS_EDA_SUMMARY_REPORT.txt",
    eda_tables=[
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "ieee_cis_dataset_overview.csv",
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "ieee_cis_missingness_top50.csv",
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "ieee_cis_transaction_amt_by_fraud.csv",
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "ieee_cis_fraud_by_productcd.csv",
    ],
)

PAYSIM_ASSETS = DatasetAssets(
    name="PaySim",
    processed_dir=ROOT_DIR / "data" / "processed" / "paysim",
    primary_processed_file=ROOT_DIR / "data" / "processed" / "paysim" / "train_processed.csv",
    eda_summary_report=ROOT_DIR / "notebooks" / "eda_outputs" / "PAYSIM_EDA_SUMMARY_REPORT.txt",
    eda_tables=[
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "paysim_split_summary.csv",
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "paysim_fraud_by_type.csv",
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "paysim_fraud_by_step.csv",
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "paysim_graph_topology_overview.csv",
    ],
)

MOUSE_ASSETS = DatasetAssets(
    name="Mouse Dynamics",
    processed_dir=ROOT_DIR / "data" / "processed" / "mouse_dynamics",
    primary_processed_file=ROOT_DIR / "data" / "processed" / "mouse_dynamics" / "mouse_events_session_summary.csv",
    eda_summary_report=ROOT_DIR / "notebooks" / "eda_outputs" / "EDA_SUMMARY_REPORT.txt",
    eda_tables=[
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "mouse_sessions_enriched.csv",
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "user_level_aggregation.csv",
        ROOT_DIR / "notebooks" / "eda_outputs" / "tables" / "outlier_comparison.csv",
    ],
)

DATASETS: dict[str, DatasetAssets] = {
    "IEEE-CIS Fraud": IEEE_ASSETS,
    "PaySim": PAYSIM_ASSETS,
    "Mouse Dynamics": MOUSE_ASSETS,
}

DATASET_SLUGS: dict[str, str] = {
    "IEEE-CIS Fraud": "ieee_cis_fraud",
    "PaySim": "paysim",
    "Mouse Dynamics": "mouse_dynamics",
}


def normalize_bank_name(bank_name: str | None) -> str:
    if bank_name is None:
        return "global"
    value = bank_name.strip().lower()
    if value in {"banka", "bank_a", "bank a"}:
        return "bank_a"
    if value in {"bankb", "bank_b", "bank b"}:
        return "bank_b"
    return "global"


def bank_name_from_label(label: str | None) -> str:
    if label is None:
        return "global"
    return normalize_bank_name(BANK_LABEL_TO_NAME.get(label, label))


def bank_label(bank_name: str | None) -> str:
    normalized = normalize_bank_name(bank_name)
    return BANK_NAME_TO_LABEL.get(normalized, "Global")


def available_bank_labels() -> list[str]:
    return ["Global", "BankA", "BankB"]


def _dataset_dir(dataset_name: str) -> Path:
    slug = DATASET_SLUGS.get(dataset_name)
    if not slug:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    return ROOT_DIR / "data" / "processed" / slug


def _load_first_json(paths: list[Path]) -> dict[str, Any] | None:
    for path in paths:
        payload = safe_json(path)
        if isinstance(payload, dict):
            return payload
    return None


def dataset_assets_for_bank(dataset_name: str, bank_name: str) -> DatasetAssets:
    normalized_bank = normalize_bank_name(bank_name)
    base_assets = DATASETS[dataset_name]

    if normalized_bank == "global":
        return base_assets

    if dataset_name == "Mouse Dynamics":
        bank_processed_dir = _dataset_dir(dataset_name) / "federated_data" / normalized_bank
        return DatasetAssets(
            name=base_assets.name,
            processed_dir=bank_processed_dir,
            primary_processed_file=bank_processed_dir / "mouse_events_session_summary.csv",
            eda_summary_report=ROOT_DIR / "outputs" / "eda" / normalized_bank / "EDA_SUMMARY_REPORT.txt",
            eda_tables=[
                ROOT_DIR / "outputs" / "eda" / normalized_bank / "tables" / "mouse_events_enriched.csv",
                ROOT_DIR / "outputs" / "eda" / normalized_bank / "tables" / "mouse_sessions_enriched.csv",
            ],
        )

    bank_processed_dir = _dataset_dir(dataset_name) / "federated_data" / normalized_bank
    return DatasetAssets(
        name=base_assets.name,
        processed_dir=bank_processed_dir,
        primary_processed_file=bank_processed_dir / "train_processed.csv",
        eda_summary_report=bank_processed_dir / "bank_split_summary.json",
        eda_tables=[
            bank_processed_dir / "train_processed.csv",
            bank_processed_dir / "test_processed.csv",
        ],
    )


def path_exists(path: Path) -> bool:
    return path.exists()


def list_files(path: Path, suffix: str) -> list[Path]:
    if not path.exists():
        return []
    return sorted([item for item in path.iterdir() if item.is_file() and item.suffix == suffix])


def safe_json(path: Path) -> dict[str, Any] | list[Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def sample_csv(path: Path, rows: int = 500) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, nrows=rows)
    except Exception:
        return None


def approximate_row_count(path: Path, max_lines: int = 1_000_000) -> int | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            count = 0
            for _line in handle:
                count += 1
                if count > max_lines:
                    return max_lines
        return max(count - 1, 0)
    except Exception:
        return None


def load_federated_metrics(bank_name: str, dataset: str = "ieee_cis") -> dict[str, Any] | None:
    normalized_bank = normalize_bank_name(bank_name)
    if normalized_bank == "global":
        paths = [
            ROOT_DIR / "artifacts" / "federated" / "federated_metrics.json",
            ROOT_DIR / "artifacts" / "federated" / f"{dataset}_federated_metrics.json",
        ]
        return _load_first_json(paths)

    paths = [
        ROOT_DIR / "outputs" / normalized_bank / "metrics" / "federated" / f"{dataset}_federated_metrics.json",
        ROOT_DIR / "outputs" / normalized_bank / "metrics" / "federated_metrics.json",
        ROOT_DIR / "artifacts" / "federated" / normalized_bank / f"{dataset}_federated_metrics.json",
    ]
    return _load_first_json(paths)


def load_shap_summary(bank_name: str) -> dict[str, Any] | None:
    normalized_bank = normalize_bank_name(bank_name)
    if normalized_bank == "global":
        return _load_first_json([ROOT_DIR / "artifacts" / "federated" / "shap_summary.json"])

    paths = [
        ROOT_DIR / "outputs" / normalized_bank / "metrics" / "federated" / "shap_summary.json",
        ROOT_DIR / "artifacts" / "federated" / normalized_bank / "shap_summary.json",
    ]
    return _load_first_json(paths)


def load_temporal_metrics(bank_name: str, dataset: str) -> dict[str, Any] | None:
    normalized_bank = normalize_bank_name(bank_name)
    if normalized_bank == "global":
        return _load_first_json([ROOT_DIR / "artifacts" / "temporal_gnn" / f"{dataset}_metrics.json"])

    paths = [
        ROOT_DIR / "outputs" / normalized_bank / "metrics" / "temporal_gnn" / f"{dataset}_metrics.json",
        ROOT_DIR / "artifacts" / "temporal_gnn" / f"{dataset}_{normalized_bank}_metrics.json",
    ]
    return _load_first_json(paths)


def mouse_checkpoint_files(bank_name: str, model_family: str | None = None) -> list[Path]:
    normalized_bank = normalize_bank_name(bank_name)
    if normalized_bank == "global":
        base_dir = ROOT_DIR / "artifacts" / "mouse_authentication"
        search_root = base_dir / model_family if model_family else base_dir
    else:
        base_dir = ROOT_DIR / "outputs" / normalized_bank / "checkpoints"
        search_root = base_dir / model_family if model_family else base_dir

    if not search_root.exists():
        return []
    return sorted([path for path in search_root.rglob("*.pt") if path.is_file()])


def mouse_metric_files(bank_name: str, model_family: str | None = None) -> list[Path]:
    normalized_bank = normalize_bank_name(bank_name)
    if normalized_bank == "global":
        base_dir = ROOT_DIR / "artifacts" / "mouse_authentication"
        search_root = base_dir / model_family if model_family else base_dir
    else:
        base_dir = ROOT_DIR / "outputs" / normalized_bank / "metrics"
        search_root = base_dir / model_family if model_family else base_dir

    if not search_root.exists():
        return []
    return sorted([path for path in search_root.rglob("*_metrics.json") if path.is_file()])
