"""Summarize matched validation results across model seeds."""

from __future__ import annotations

from argparse import ArgumentParser
import json
import math
from pathlib import Path
from typing import Any

from app.agents.federated_learning.biometric.matched_evaluation import (
    _check_run,
    _file_sha256,
    _read_json,
)
from app.agents.federated_learning.biometric.run_artifacts import latest_round
from app.agents.federated_learning.biometric.uncertainty import summarize_seed_estimates

_BANKS = ("bank_a", "bank_b")
_CONDITIONS = ("global", "blend", "finetune")
_METRICS = ("accuracy", "precision", "recall", "f1", "far", "frr", "eer", "roc_auc")
_POLICIES = ("similarity_only", "independent_anomaly", "independent_three_signal")
_POLICY_METRICS = ("accuracy", "f1", "far", "frr", "mfa_rate", "review_rate", "coverage")
_VARYING_CONFIG = {"random_seed", "output_root", "debug"}


def _number(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError("Expected a finite numeric result")
    return float(value)


def _paired_comparisons(payload: dict[str, Any], names: tuple[str, ...]) -> dict[str, Any]:
    if not payload.get("available"):
        raise ValueError("A required paired comparison is unavailable")
    comparisons = payload["comparisons"]
    result: dict[str, Any] = {}
    for name in names:
        result[name] = {}
        for metric in ("accuracy", "f1", "far", "frr"):
            source = comparisons[name][metric]
            counts = [source[field] for field in (
                "replicates_requested", "replicates_used", "replicates_missing_class"
            )]
            if (
                any(type(count) is not int or count < 0 for count in counts)
                or counts[1] + counts[2] != counts[0]
                or counts[0] < 100
                or counts[1] < 2
                or source["method"] != "paired_session_bootstrap_conditional_on_classes"
            ):
                raise ValueError("Invalid paired bootstrap metadata")
            result[name][metric] = {
                "point": _number(source["point"]),
                "lower_95": _number(source["lower_95"]),
                "upper_95": _number(source["upper_95"]),
                "replicates_requested": counts[0],
                "replicates_used": counts[1],
                "replicates_missing_class": counts[2],
                "method": source["method"],
            }
    return result


def summarize_matched_runs(
    run_roots: list[Path], result_paths: list[Path], *, expected_seeds: tuple[int, ...]
) -> dict[str, Any]:
    if len(expected_seeds) < 3 or len(set(expected_seeds)) != len(expected_seeds):
        raise ValueError("At least three distinct expected model seeds are required")
    if len(run_roots) != len(expected_seeds) or len(result_paths) != len(expected_seeds):
        raise ValueError("Exactly one run and matched result per expected seed is required")
    reference_config: dict[str, Any] | None = None
    reference_result: tuple[Any, ...] | None = None
    results: dict[int, dict[str, Any]] = {}
    for root, result_path in zip(run_roots, result_paths):
        root = root.resolve()
        summary = _read_json(root / "federated_run_summary.json")
        result = _read_json(result_path)
        config = summary.get("config")
        if not isinstance(config, dict):
            raise ValueError(f"Missing run configuration: {root}")
        targets = {bank: config.get(f"{bank}_target_user_id") for bank in _BANKS}
        _check_run(summary, targets, final_test=result.get("evaluation_split") == "test")
        seed = config.get("random_seed")
        if type(seed) is not int or seed not in expected_seeds or seed in results:
            raise ValueError("Each expected model seed must appear exactly once")
        round_index = latest_round(root)
        checkpoint = root / f"round_{round_index}" / "global" / "model.pt"
        if result.get("global_checkpoint_sha256") != _file_sha256(checkpoint):
            raise ValueError(f"Matched result does not match the global checkpoint: {root}")
        split_seed = config.get("split_seed")
        split_seed = seed if split_seed is None else split_seed
        if (
            result.get("random_seed") != seed
            or result.get("split_seed") != split_seed
            or result.get("round") != round_index
            or result.get("model_type") != config.get("model_type")
            or result.get("initialization_type") != summary.get("initialization_type")
            or result.get("evaluation_split") not in {"validation", "test"}
        ):
            raise ValueError(f"Matched result metadata does not match its run: {root}")
        stable_config = {key: value for key, value in config.items() if key not in _VARYING_CONFIG}
        if reference_config is None:
            reference_config = stable_config
        elif stable_config != reference_config:
            raise ValueError("Run configurations differ beyond model seed and output path")
        common = (
            result["model_type"], result["initialization_type"], result["split_seed"],
            result["evaluation_split"], result.get("blend_alpha"), result.get("finetune_epochs"),
            result.get("identity_protocol"),
        )
        if reference_result is None:
            reference_result = common
        elif common != reference_result:
            raise ValueError("Matched evaluation settings differ between seeds")
        results[seed] = result

    ordered = [results[seed] for seed in expected_seeds]
    assert reference_result is not None and reference_config is not None
    model_type, initialization, split_seed, split, alpha, epochs, protocol = reference_result
    output: dict[str, Any] = {
        "schema_version": 1,
        "model_type": model_type,
        "initialization_type": initialization,
        "model_seeds": list(expected_seeds),
        "split_seed": split_seed,
        "evaluation_split": split,
        "blend_alpha": alpha,
        "finetune_epochs": epochs,
        "identity_protocol": protocol,
        "seed_spread_method": "empirical_seed_percentiles_not_confidence_interval",
        "bootstrap_note": (
            "Paired-session intervals are conditional on fixed fitted models and thresholds; "
            "they do not capture between-identity uncertainty."
        ),
        "policy_operating_definition": (
            "FAR and FRR measure immediate allow versus non-allow; MFA and review both count "
            "as non-allow. Review rate counts manual review only."
        ),
        "banks": {},
    }
    for bank in _BANKS:
        bank_result: dict[str, Any] = {
            "models": {}, "policies": {}, "paired_deltas_by_seed": {},
            "policy_paired_deltas_by_seed": {},
        }
        for condition in _CONDITIONS:
            expected_review_rate = reference_config.get("quality_review_rate")
            if expected_review_rate is None:
                expected_review_rate = 0.10
            if any(
                _number(item["policies"][bank][condition]["quality_target_review_rate"])
                != _number(expected_review_rate)
                for item in ordered
            ):
                raise ValueError(f"{bank} quality calibration settings differ between runs")
            bank_result["models"][condition] = {
                metric: summarize_seed_estimates(
                    _number(item["banks"][bank][condition][metric]) for item in ordered
                ).to_dict()
                for metric in _METRICS
            }
            bank_result["policies"][condition] = {
                policy: {
                    metric: summarize_seed_estimates(
                        _number(item["policies"][bank][condition]["variants"][policy][metric])
                        for item in ordered
                    ).to_dict()
                    for metric in _POLICY_METRICS
                }
                for policy in _POLICIES
            }
        for seed, item in zip(expected_seeds, ordered):
            bank_result["paired_deltas_by_seed"][str(seed)] = _paired_comparisons(
                item["paired_deltas"][bank], ("blend_minus_global", "finetune_minus_global")
            )
            bank_result["policy_paired_deltas_by_seed"][str(seed)] = {
                condition: _paired_comparisons(
                    item["policies"][bank][condition]["paired_delta_vs_similarity_only"],
                    ("independent_anomaly", "independent_three_signal"),
                )
                for condition in _CONDITIONS
            }
        output["banks"][bank] = bank_result
    return output


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", action="append", required=True, help="Repeat once per seed")
    parser.add_argument("--result", action="append", required=True, help="Matched JSON in run-root order")
    parser.add_argument("--expected-seeds", required=True, help="Comma-separated required model seeds")
    parser.add_argument("--output", required=True, help="New public aggregate JSON file")
    args = parser.parse_args(argv)
    seeds = tuple(int(value.strip()) for value in args.expected_seeds.split(","))
    output = Path(args.output).resolve()
    roots = [Path(path).resolve() for path in args.run_root]
    if output.exists() or any(output == root or root in output.parents for root in roots):
        raise ValueError("Output must be a new file outside source runs")
    result = summarize_matched_runs(roots, [Path(path) for path in args.result], expected_seeds=seeds)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
