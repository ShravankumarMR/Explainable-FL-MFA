from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agents.federated_learning.biometric.matched_evaluation import _file_sha256
from app.agents.federated_learning.biometric.matched_summary import summarize_matched_runs


@pytest.fixture
def matched_runs(tmp_path: Path) -> tuple[list[Path], list[Path]]:
    roots: list[Path] = []
    paths: list[Path] = []
    metrics = {name: 0.5 for name in (
        "accuracy", "precision", "recall", "f1", "far", "frr", "eer", "roc_auc"
    )}
    policy_metrics = {name: 0.5 for name in (
        "accuracy", "f1", "far", "frr", "mfa_rate", "review_rate", "coverage"
    )}
    interval = {
        "point": 0.1, "lower_95": -0.1, "upper_95": 0.2,
        "replicates_requested": 500, "replicates_used": 499,
        "replicates_missing_class": 1, "method": "paired_session_bootstrap_conditional_on_classes",
    }

    def comparisons(names: tuple[str, ...]) -> dict:
        return {
            "available": True,
            "comparisons": {
                name: {metric: dict(interval) for metric in ("accuracy", "f1", "far", "frr")}
                for name in names
            },
        }

    for seed in (42, 43, 44):
        root = tmp_path / f"run{seed}"
        checkpoint = root / "round_1" / "global" / "model.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(str(seed).encode())
        summary = {
            "config": {
                "model_type": "siamese_tcn", "random_seed": seed, "split_seed": 7,
                "output_root": str(root), "pretrained_checkpoint": None,
                "heldout_validation_fraction": 0.2, "evaluate_test_each_round": False,
                "bank_a_target_user_id": "private_a", "bank_b_target_user_id": "private_b",
            },
            "initialization_type": "random",
            "transfer_learning": {"enabled": False, "initialization_type": "random"},
            "rounds": [{"round": 1, "banks": {"bank_a": {}, "bank_b": {}}}],
        }
        (root / "federated_run_summary.json").write_text(json.dumps(summary), encoding="utf-8")
        result = {
            "model_type": "siamese_tcn", "initialization_type": "random",
            "random_seed": seed, "split_seed": 7, "round": 1,
            "global_checkpoint_sha256": _file_sha256(checkpoint),
            "evaluation_split": "validation", "blend_alpha": 0.7,
            "finetune_epochs": 1, "identity_protocol": "heldout_sessions_seen_impostor_identities",
            "banks": {
                bank: {name: dict(metrics) for name in ("global", "blend", "finetune")}
                for bank in ("bank_a", "bank_b")
            },
            "policies": {
                bank: {
                    condition: {
                        "quality_target_review_rate": 0.10,
                        "variants": {variant: dict(policy_metrics) for variant in (
                            "similarity_only", "independent_anomaly", "independent_three_signal"
                        )},
                        "paired_delta_vs_similarity_only": comparisons(
                            ("independent_anomaly", "independent_three_signal")
                        ),
                    }
                    for condition in ("global", "blend", "finetune")
                }
                for bank in ("bank_a", "bank_b")
            },
            "paired_deltas": {
                bank: comparisons(("blend_minus_global", "finetune_minus_global"))
                for bank in ("bank_a", "bank_b")
            },
        }
        result_path = tmp_path / f"result{seed}.json"
        result_path.write_text(json.dumps(result), encoding="utf-8")
        roots.append(root)
        paths.append(result_path)
    return roots, paths


def test_summarize_complete_matched_seeds_without_private_data(matched_runs) -> None:
    roots, paths = matched_runs
    result = summarize_matched_runs(roots, paths, expected_seeds=(42, 43, 44))
    spread = result["banks"]["bank_a"]["models"]["blend"]["eer"]
    assert spread["seed_count"] == 3
    assert spread["method"] == "empirical_seed_percentiles"
    assert result["banks"]["bank_a"]["paired_deltas_by_seed"]["42"]["blend_minus_global"]["far"]["point"] == 0.1
    assert "private_a" not in str(result) and "threshold" not in str(result).replace(
        "fixed fitted models and thresholds", ""
    )


def test_summarize_rejects_missing_seed(matched_runs) -> None:
    roots, paths = matched_runs
    with pytest.raises(ValueError, match="one run"):
        summarize_matched_runs(roots[:-1], paths[:-1], expected_seeds=(42, 43, 44))


def test_summarize_rejects_mismatched_checkpoint(matched_runs) -> None:
    roots, paths = matched_runs
    (roots[0] / "round_1" / "global" / "model.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        summarize_matched_runs(roots, paths, expected_seeds=(42, 43, 44))


def test_summarize_rejects_changed_target(matched_runs) -> None:
    roots, paths = matched_runs
    summary_path = roots[1] / "federated_run_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary["config"]["bank_a_target_user_id"] = "different"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    with pytest.raises(ValueError, match="configurations differ"):
        summarize_matched_runs(roots, paths, expected_seeds=(42, 43, 44))
