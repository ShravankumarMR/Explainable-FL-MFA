from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from app.data_engineering.pipelines import federated_bank_split


def _write_processed_files(root_dir: Path, dataset: str, train_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    processed_dir = root_dir / "data" / "processed" / dataset
    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(processed_dir / "train_processed.csv", index=False)
    test_df.to_csv(processed_dir / "test_processed.csv", index=False)


def test_write_bank_splits_materializes_entity_exclusive_ieee_splits(tmp_path: Path, monkeypatch) -> None:
    train_df = pd.DataFrame(
        {
            "card1": [1000, 1000, 2000, 2000],
            "card2": [1, 1, 2, 2],
            "addr1": [10, 10, 20, 20],
            "isFraud": [0, 1, 0, 1],
            "TransactionID": [1, 2, 3, 4],
        }
    )
    test_df = pd.DataFrame(
        {
            "card1": [1000, 3000],
            "card2": [1, 3],
            "addr1": [10, 30],
            "isFraud": [0, 1],
            "TransactionID": [5, 6],
        }
    )
    _write_processed_files(tmp_path, "ieee_cis_fraud", train_df, test_df)
    monkeypatch.setattr(federated_bank_split, "ROOT_DIR", tmp_path)

    summary = federated_bank_split._write_bank_splits("ieee_cis_fraud", seed=42)

    bank_a_train = pd.read_csv(tmp_path / "data" / "processed" / "ieee_cis_fraud" / "federated_data" / "bank_a" / "train_processed.csv")
    bank_b_train = pd.read_csv(tmp_path / "data" / "processed" / "ieee_cis_fraud" / "federated_data" / "bank_b" / "train_processed.csv")

    assert summary["constraints"]["exclusive_assignment"] is True
    assert summary["constraints"]["train_entity_overlap"] == []
    assert len(bank_a_train) + len(bank_b_train) == len(train_df)
    assert set(bank_a_train["card1"]).isdisjoint(set(bank_b_train["card1"]))


def test_write_bank_splits_writes_summary_for_paysim(tmp_path: Path, monkeypatch) -> None:
    train_df = pd.DataFrame(
        {
            "nameOrig": ["c1", "c2", "c3", "c4"],
            "nameDest": ["m1", "m2", "m3", "m4"],
            "isFraud": [0, 1, 0, 1],
        }
    )
    test_df = pd.DataFrame(
        {
            "nameOrig": ["c2", "c5"],
            "nameDest": ["m8", "m9"],
            "isFraud": [0, 1],
        }
    )
    _write_processed_files(tmp_path, "paysim", train_df, test_df)
    monkeypatch.setattr(federated_bank_split, "ROOT_DIR", tmp_path)

    federated_bank_split._write_bank_splits("paysim", seed=42)

    summary_path = tmp_path / "data" / "processed" / "paysim" / "bank_split_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))

    assert payload["dataset"] == "paysim"
    assert payload["seed"] == 42
    assert payload["constraints"]["exclusive_assignment"] is True
    assert payload["banks"]["bank_a"]["train_rows"] + payload["banks"]["bank_b"]["train_rows"] == len(train_df)