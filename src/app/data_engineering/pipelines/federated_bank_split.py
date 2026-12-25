from __future__ import annotations

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[4]


def _normalize_dataset(dataset: str) -> str:
    value = dataset.strip().lower()
    if value in {"ieee", "ieee_cis", "ieee-cis", "ieee_cis_fraud"}:
        return "ieee_cis_fraud"
    if value in {"paysim"}:
        return "paysim"
    raise ValueError(f"Unsupported dataset: {dataset}")


def _processed_dir(dataset: str) -> Path:
    return ROOT_DIR / "data" / "processed" / dataset


def _candidate_entity_columns(dataset: str) -> list[str]:
    if dataset == "ieee_cis_fraud":
        return ["card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2"]
    if dataset == "paysim":
        return ["nameOrig"]
    raise ValueError(f"Unsupported dataset for entity columns: {dataset}")


def _build_entity_id(frame: pd.DataFrame, columns: Iterable[str]) -> pd.Series:
    parts: list[pd.Series] = []
    for col in columns:
        if col in frame.columns:
            parts.append(frame[col].fillna("unknown").astype(str))
    if not parts:
        raise ValueError("None of the requested entity key columns were found in the dataframe.")
    entity_id = parts[0]
    for part in parts[1:]:
        entity_id = entity_id + "|" + part
    return entity_id


def _stable_bank_for_unseen(entity_id: str, seed: int) -> str:
    digest = hashlib.md5(f"{seed}:{entity_id}".encode("utf-8")).hexdigest()
    return "bank_a" if int(digest[:8], 16) % 2 == 0 else "bank_b"


def _assign_entity_banks(train_entities: pd.Series, seed: int) -> dict[str, str]:
    unique_entities = np.array(sorted(train_entities.astype(str).unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique_entities)

    midpoint = len(unique_entities) // 2
    bank_a_entities = set(unique_entities[:midpoint])
    mapping: dict[str, str] = {}
    for entity in unique_entities:
        mapping[str(entity)] = "bank_a" if entity in bank_a_entities else "bank_b"
    return mapping


def _write_bank_splits(dataset: str, seed: int) -> dict[str, object]:
    processed_dir = _processed_dir(dataset)
    train_path = processed_dir / "train_processed.csv"
    test_path = processed_dir / "test_processed.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Missing required processed files under {processed_dir}")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    entity_cols = _candidate_entity_columns(dataset)
    train_entities = _build_entity_id(train_df, entity_cols)
    test_entities = _build_entity_id(test_df, entity_cols)

    mapping = _assign_entity_banks(train_entities, seed)

    train_bank = train_entities.astype(str).map(lambda value: mapping.get(value, _stable_bank_for_unseen(value, seed)))
    test_bank = test_entities.astype(str).map(lambda value: mapping.get(value, _stable_bank_for_unseen(value, seed)))

    out_root = processed_dir / "federated_data"
    bank_dirs = {
        "bank_a": out_root / "bank_a",
        "bank_b": out_root / "bank_b",
    }
    for bank_dir in bank_dirs.values():
        bank_dir.mkdir(parents=True, exist_ok=True)

    train_by_bank = {
        "bank_a": train_df.loc[train_bank == "bank_a"].copy(),
        "bank_b": train_df.loc[train_bank == "bank_b"].copy(),
    }
    test_by_bank = {
        "bank_a": test_df.loc[test_bank == "bank_a"].copy(),
        "bank_b": test_df.loc[test_bank == "bank_b"].copy(),
    }

    for bank_name in ("bank_a", "bank_b"):
        train_by_bank[bank_name].to_csv(bank_dirs[bank_name] / "train_processed.csv", index=False)
        test_by_bank[bank_name].to_csv(bank_dirs[bank_name] / "test_processed.csv", index=False)

    entity_to_bank: dict[str, str] = {}
    for entity, bank in mapping.items():
        entity_to_bank[entity] = bank

    train_entities_bank_a = set(train_entities[train_bank == "bank_a"].astype(str).unique())
    train_entities_bank_b = set(train_entities[train_bank == "bank_b"].astype(str).unique())
    overlap = sorted(train_entities_bank_a.intersection(train_entities_bank_b))

    summary: dict[str, object] = {
        "dataset": dataset,
        "seed": seed,
        "entity_columns": entity_cols,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "banks": {
            "bank_a": {
                "train_rows": int(len(train_by_bank["bank_a"])),
                "test_rows": int(len(test_by_bank["bank_a"])),
                "train_entities": int(len(train_entities_bank_a)),
            },
            "bank_b": {
                "train_rows": int(len(train_by_bank["bank_b"])),
                "test_rows": int(len(test_by_bank["bank_b"])),
                "train_entities": int(len(train_entities_bank_b)),
            },
        },
        "constraints": {
            "train_entity_overlap": overlap,
            "exclusive_assignment": len(overlap) == 0,
        },
        "entity_to_bank_count": len(entity_to_bank),
    }

    summary_path = processed_dir / "bank_split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Create deterministic BankA/BankB splits for IEEE-CIS and PaySim.")
    parser.add_argument("--dataset", choices=["ieee_cis_fraud", "paysim", "all"], default="all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    datasets = ["ieee_cis_fraud", "paysim"] if args.dataset == "all" else [_normalize_dataset(args.dataset)]

    for dataset in datasets:
        summary = _write_bank_splits(dataset, seed=args.seed)
        print(
            f"[{dataset}] seed={args.seed} bank_a_train={summary['banks']['bank_a']['train_rows']} "
            f"bank_b_train={summary['banks']['bank_b']['train_rows']} exclusive={summary['constraints']['exclusive_assignment']}"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
