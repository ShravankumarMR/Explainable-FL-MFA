"""Load and compare validated evidence for matched federated-learning runs."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from app.agents.federated_learning.biometric.matched_summary import (
    summarize_matched_runs,
)

_CONFIG_FIELDS_EXCLUDED_FOR_ARCHITECTURE_COMPARISON = {
    "model_type",
    "output_root",
    "random_seed",
}
_COMPARISON_SUMMARY_FIELDS = (
    "initialization_type",
    "split_seed",
    "evaluation_split",
    "identity_protocol",
    "blend_alpha",
    "finetune_epochs",
)
_TARGET_FIELDS = ("bank_a_target_user_id", "bank_b_target_user_id")
_BANKS = ("bank_a", "bank_b")
_CONDITIONS = ("global", "blend", "finetune")
_MODEL_RATE_FIELDS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "far",
    "frr",
    "eer",
    "roc_auc",
)
_POLICY_RATE_FIELDS = (
    "accuracy",
    "f1",
    "far",
    "frr",
    "mfa_rate",
    "review_rate",
    "coverage",
)
_POLICIES = ("similarity_only", "independent_anomaly", "independent_three_signal")
_PAIRED_COMPARISONS = (
    "blend_minus_global",
    "finetune_minus_global",
    "independent_anomaly",
    "independent_three_signal",
)
_PAIRED_METRICS = ("accuracy", "f1", "far", "frr")
_PAIRING_LIMITATION = (
    "Split/config compatibility is not proof that the same dataset or sessions were used."
)


@dataclass(frozen=True)
class EvidenceData:
    summary: dict[str, Any]
    seed_results: dict[int, dict[str, Any]]
    run_configs: dict[int, dict[str, Any]]
    checkpoint_bytes: dict[int, int]


def _read_json_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _validate_rate(value: Any, label: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 <= value <= 1
    ):
        raise ValueError(f"{label} must be finite and within [0, 1]")


def _validate_rates(summary: dict[str, Any], seed_results: dict[int, dict[str, Any]]) -> None:
    for seed, result in seed_results.items():
        for bank in _BANKS:
            for condition in _CONDITIONS:
                model_metrics = result["banks"][bank][condition]
                for metric in _MODEL_RATE_FIELDS:
                    _validate_rate(
                        model_metrics[metric],
                        f"Seed {seed} {bank} {condition} {metric}",
                    )
                for policy in _POLICIES:
                    policy_metrics = result["policies"][bank][condition]["variants"][policy]
                    for metric in _POLICY_RATE_FIELDS:
                        _validate_rate(
                            policy_metrics[metric],
                            f"Seed {seed} {bank} {condition} {policy} {metric}",
                        )

    for bank in _BANKS:
        bank_summary = summary["banks"][bank]
        for condition in _CONDITIONS:
            for metric in _MODEL_RATE_FIELDS:
                estimate = bank_summary["models"][condition][metric]
                for field in ("point", "spread_lower_95", "spread_upper_95"):
                    _validate_rate(
                        estimate[field],
                        f"{bank} {condition} {metric} {field}",
                    )
            for policy in _POLICIES:
                for metric in _POLICY_RATE_FIELDS:
                    estimate = bank_summary["policies"][condition][policy][metric]
                    for field in ("point", "spread_lower_95", "spread_upper_95"):
                        _validate_rate(
                            estimate[field],
                            f"{bank} {condition} {policy} {metric} {field}",
                        )


def _validate_paired_interval_order(summary: dict[str, Any]) -> None:
    def check_comparisons(bank: str, comparisons: dict[str, Any]) -> None:
        for comparison_name, interval_metrics in comparisons.items():
            if comparison_name not in _PAIRED_COMPARISONS:
                continue
            for metric in _PAIRED_METRICS:
                interval = interval_metrics[metric]
                lower = interval["lower_95"]
                upper = interval["upper_95"]
                if lower > upper:
                    raise ValueError(
                        f"Paired interval lower bound exceeds upper bound: "
                        f"{bank} {comparison_name} {metric}"
                    )

    for bank in _BANKS:
        bank_summary = summary["banks"][bank]
        for comparisons in bank_summary["paired_deltas_by_seed"].values():
            check_comparisons(bank, comparisons)
        for condition_comparisons in bank_summary["policy_paired_deltas_by_seed"].values():
            for comparisons in condition_comparisons.values():
                check_comparisons(bank, comparisons)


def load_evidence(
    run_roots: list[Path],
    result_paths: list[Path],
    expected_seeds: tuple[int, ...],
) -> EvidenceData:
    """Validate matched artifacts and load their per-seed public metadata."""
    aggregate = summarize_matched_runs(
        run_roots, result_paths, expected_seeds=expected_seeds
    )
    seed_results: dict[int, dict[str, Any]] = {}
    run_configs: dict[int, dict[str, Any]] = {}
    checkpoint_bytes: dict[int, int] = {}

    for run_root, result_path in zip(run_roots, result_paths):
        root = run_root.resolve()
        run_summary = _read_json_object(root / "federated_run_summary.json")
        result = _read_json_object(result_path)
        config = run_summary.get("config")
        if not isinstance(config, dict):
            raise ValueError(f"Missing run configuration: {root}")

        seed = config.get("random_seed")
        if type(seed) is not int or seed not in expected_seeds:
            raise ValueError(f"Invalid or unexpected seed in run configuration: {root}")
        if result.get("random_seed") != seed:
            raise ValueError(f"Matched result seed does not match its run: {root}")
        if seed in seed_results:
            raise ValueError(f"Duplicate run for model seed {seed}")

        # The summarizer validated this result round against the run's latest recorded round.
        round_index = result.get("round")
        if type(round_index) is not int or round_index < 1:
            raise ValueError(f"Invalid validated round metadata for model seed {seed}")
        checkpoint = root / f"round_{round_index}" / "global" / "model.pt"
        seed_results[seed] = result
        run_configs[seed] = config
        checkpoint_bytes[seed] = checkpoint.stat().st_size

    if set(seed_results) != set(expected_seeds):
        raise ValueError("Loaded run and result artifacts do not cover every expected seed")
    _validate_rates(aggregate, seed_results)
    _validate_paired_interval_order(aggregate)
    return EvidenceData(
        summary=aggregate,
        seed_results=seed_results,
        run_configs=run_configs,
        checkpoint_bytes=checkpoint_bytes,
    )


def _incompatible(reason: str) -> tuple[bool, str]:
    return False, f"{reason} {_PAIRING_LIMITATION}"


def architecture_compatibility(
    left: EvidenceData, right: EvidenceData
) -> tuple[bool, str]:
    """Check that two architectures differ only in model and output-specific metadata."""
    left_architecture = left.summary.get("model_type")
    right_architecture = right.summary.get("model_type")
    if not isinstance(left_architecture, str) or not isinstance(right_architecture, str):
        return _incompatible("Architecture metadata is missing.")
    if left_architecture == right_architecture:
        return _incompatible("The compared runs must use distinct architectures.")

    left_seeds = set(left.seed_results)
    right_seeds = set(right.seed_results)
    if (
        not left_seeds
        or left_seeds != right_seeds
        or left_seeds != set(left.run_configs)
        or right_seeds != set(right.run_configs)
        or set(left.summary.get("model_seeds", [])) != left_seeds
        or set(right.summary.get("model_seeds", [])) != right_seeds
    ):
        return _incompatible("The compared runs do not have the same complete seed set.")

    for field in _COMPARISON_SUMMARY_FIELDS:
        if field not in left.summary or field not in right.summary:
            return _incompatible(f"Required comparison metadata is missing: {field}.")
        if left.summary[field] != right.summary[field]:
            return _incompatible(f"Comparison metadata differs: {field}.")

    for seed in sorted(left_seeds):
        left_config = left.run_configs[seed]
        right_config = right.run_configs[seed]
        for field in (*_TARGET_FIELDS, "heldout_validation_fraction"):
            if (
                field not in left_config
                or field not in right_config
                or left_config[field] is None
                or right_config[field] is None
            ):
                return _incompatible(f"Required run configuration is missing: {field}.")

        left_stable_config = {
            key: value
            for key, value in left_config.items()
            if key not in _CONFIG_FIELDS_EXCLUDED_FOR_ARCHITECTURE_COMPARISON
        }
        right_stable_config = {
            key: value
            for key, value in right_config.items()
            if key not in _CONFIG_FIELDS_EXCLUDED_FOR_ARCHITECTURE_COMPARISON
        }
        if left_stable_config != right_stable_config:
            differing_fields = sorted(
                key
                for key in left_stable_config.keys() | right_stable_config.keys()
                if left_stable_config.get(key) != right_stable_config.get(key)
                or (key in left_stable_config) != (key in right_stable_config)
            )
            field = differing_fields[0] if differing_fields else "unknown"
            return _incompatible(f"Run configuration differs for {field}.")

    return (
        True,
        "Distinct architectures have compatible split and configuration metadata. "
        + _PAIRING_LIMITATION,
    )
