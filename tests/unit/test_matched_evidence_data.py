from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from app.agents.federated_learning.biometric.matched_evaluation import _file_sha256
from app.ui import matched_evidence_page as charts
from app.ui.matched_evidence_data import (
    EvidenceData,
    architecture_compatibility,
    load_evidence,
)
from app.ui.biometric_presentation import demo_examples, evidence_status
from app.agents.federated_learning.biometric.inference_service import BiometricSample

_SEEDS = (42, 43, 44)
_METRICS = ("accuracy", "precision", "recall", "f1", "far", "frr", "eer", "roc_auc")
_POLICY_METRICS = ("accuracy", "f1", "far", "frr", "mfa_rate", "review_rate", "coverage")
_POLICIES = ("similarity_only", "independent_anomaly", "independent_three_signal")
_CONDITIONS = ("global", "blend", "finetune")


def _comparisons(names: tuple[str, ...]) -> dict[str, Any]:
    interval = {
        "point": 0.1,
        "lower_95": -0.1,
        "upper_95": 0.2,
        "replicates_requested": 500,
        "replicates_used": 499,
        "replicates_missing_class": 1,
        "method": "paired_session_bootstrap_conditional_on_classes",
    }
    return {
        "available": True,
        "comparisons": {
            name: {
                metric: dict(interval)
                for metric in ("accuracy", "f1", "far", "frr")
            }
            for name in names
        },
    }


def _make_runs(
    base: Path,
    label: str,
    architecture: str = "siamese_tcn",
    config_changes: dict[str, Any] | None = None,
) -> tuple[list[Path], list[Path]]:
    roots: list[Path] = []
    result_paths: list[Path] = []
    config_changes = config_changes or {}

    for seed in _SEEDS:
        root = base / f"{label}_run{seed}"
        checkpoint = root / "round_1" / "global" / "model.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(f"serialized-checkpoint-{label}-{seed}".encode())
        config = {
            "model_type": architecture,
            "random_seed": seed,
            "split_seed": config_changes.get("split_seed", 7),
            "output_root": str(root),
            "pretrained_checkpoint": None,
            "heldout_validation_fraction": config_changes.get(
                "heldout_validation_fraction", 0.2
            ),
            "evaluate_test_each_round": False,
            "bank_a_target_user_id": config_changes.get(
                "bank_a_target_user_id", "private_a"
            ),
            "bank_b_target_user_id": config_changes.get(
                "bank_b_target_user_id", "private_b"
            ),
            "rounds": 2,
            "local_epochs": 2,
            "learning_rate": config_changes.get("learning_rate", 0.001),
            "weight_decay": 0.0001,
        }
        run_summary = {
            "config": config,
            "initialization_type": "random",
            "transfer_learning": {"enabled": False, "initialization_type": "random"},
            "rounds": [{"round": 1, "banks": {"bank_a": {}, "bank_b": {}}}],
        }
        (root / "federated_run_summary.json").write_text(
            json.dumps(run_summary), encoding="utf-8"
        )
        metrics = {name: 0.5 for name in _METRICS}
        policy_metrics = {name: 0.5 for name in _POLICY_METRICS}
        result = {
            "model_type": architecture,
            "initialization_type": "random",
            "random_seed": seed,
            "split_seed": config["split_seed"],
            "round": 1,
            "global_checkpoint_sha256": _file_sha256(checkpoint),
            "evaluation_split": "validation",
            "blend_alpha": 0.7,
            "finetune_epochs": 1,
            "identity_protocol": "heldout_sessions_seen_impostor_identities",
            "banks": {
                bank: {
                    condition: dict(metrics) for condition in _CONDITIONS
                }
                for bank in ("bank_a", "bank_b")
            },
            "policies": {
                bank: {
                    condition: {
                        "quality_target_review_rate": 0.10,
                        "variants": {
                            policy: dict(policy_metrics) for policy in _POLICIES
                        },
                        "paired_delta_vs_similarity_only": _comparisons(
                            ("independent_anomaly", "independent_three_signal")
                        ),
                    }
                    for condition in _CONDITIONS
                }
                for bank in ("bank_a", "bank_b")
            },
            "paired_deltas": {
                bank: _comparisons(("blend_minus_global", "finetune_minus_global"))
                for bank in ("bank_a", "bank_b")
            },
        }
        result_path = base / f"{label}_result{seed}.json"
        result_path.write_text(json.dumps(result), encoding="utf-8")
        roots.append(root)
        result_paths.append(result_path)
    return roots, result_paths


@pytest.fixture
def matched_runs(tmp_path: Path) -> tuple[list[Path], list[Path]]:
    return _make_runs(tmp_path, "siamese")


def test_load_evidence_returns_validated_seed_data_and_checkpoint_bytes(matched_runs) -> None:
    roots, paths = matched_runs
    stale_checkpoint = roots[0] / "round_9" / "global" / "model.pt"
    stale_checkpoint.parent.mkdir(parents=True)
    stale_checkpoint.write_bytes(b"not-the-recorded-round")
    evidence = load_evidence(roots, paths, _SEEDS)

    assert evidence.summary["model_seeds"] == list(_SEEDS)
    assert set(evidence.seed_results) == set(_SEEDS)
    assert evidence.run_configs[42]["bank_a_target_user_id"] == "private_a"
    assert evidence.seed_results[42]["banks"]["bank_a"]["global"]["eer"] == 0.5
    assert evidence.checkpoint_bytes == {
        seed: (roots[index] / "round_1" / "global" / "model.pt").stat().st_size
        for index, seed in enumerate(_SEEDS)
    }


def test_evidence_charts_match_all_source_metrics_and_intervals(matched_runs) -> None:
    roots, paths = matched_runs
    sources = []
    for seed_index, path in enumerate(paths):
        source = json.loads(path.read_text(encoding="utf-8"))
        for bank_index, bank in enumerate(("bank_a", "bank_b")):
            for condition_index, condition in enumerate(_CONDITIONS):
                for metric_index, metric in enumerate(_METRICS):
                    source["banks"][bank][condition][metric] = (
                        0.1 + 0.1 * bank_index + 0.05 * condition_index
                        + 0.01 * metric_index + 0.005 * seed_index
                    )
                variants = source["policies"][bank][condition]["variants"]
                for policy_index, policy in enumerate(_POLICIES):
                    for metric_index, metric in enumerate(_POLICY_METRICS):
                        variants[policy][metric] = (
                            0.1 + 0.1 * bank_index + 0.04 * condition_index
                            + 0.02 * policy_index + 0.003 * metric_index + 0.001 * seed_index
                        )
                comparisons = source["policies"][bank][condition][
                    "paired_delta_vs_similarity_only"
                ]["comparisons"]
                for policy_index, policy in enumerate(charts._POLICY_DELTAS):
                    for metric_index, metric in enumerate(charts._DELTA_METRICS):
                        point = 0.01 * (bank_index + condition_index + policy_index + metric_index + seed_index)
                        comparisons[policy][metric].update(
                            point=point, lower_95=point - 0.1, upper_95=point + 0.2
                        )
            comparisons = source["paired_deltas"][bank]["comparisons"]
            for comparison_index, comparison in enumerate(charts._PERSONALISATION_DELTAS):
                for metric_index, metric in enumerate(charts._DELTA_METRICS):
                    point = 0.01 * (bank_index + comparison_index + metric_index + seed_index)
                    comparisons[comparison][metric].update(
                        point=point, lower_95=point - 0.2, upper_95=point + 0.1
                    )
        path.write_text(json.dumps(source), encoding="utf-8")
        sources.append(source)

    evidence = load_evidence(roots, paths, _SEEDS)
    for bank in ("bank_a", "bank_b"):
        for condition in _CONDITIONS:
            policy_figure = charts._policy_figure(evidence, bank, condition)
            for policy_index, policy in enumerate(_POLICIES):
                for metric_index, metric in enumerate(charts._POLICY_METRICS):
                    expected = np.median([
                        source["policies"][bank][condition]["variants"][policy][metric]
                        for source in sources
                    ])
                    assert policy_figure.data[policy_index].y[metric_index] == pytest.approx(expected)
            for comparison in charts._POLICY_DELTAS:
                for metric in charts._DELTA_METRICS:
                    rows = charts._delta_rows(evidence, bank, "policy", condition, comparison, metric)
                    figure = charts._delta_figure(rows, metric)
                    for index, (row, source) in enumerate(zip(rows, sources)):
                        interval = source["policies"][bank][condition][
                            "paired_delta_vs_similarity_only"
                        ]["comparisons"][comparison][metric]
                        assert row["Delta"] == interval["point"]
                        assert row["Lower 95%"] == interval["lower_95"]
                        assert row["Upper 95%"] == interval["upper_95"]
                        assert list(figure.data[index].x) == [interval["lower_95"], interval["upper_95"]]
                        assert figure.data[-1].x[index] == interval["point"]
                        assert row["Replicates used"] == interval["replicates_used"]
                        assert row["Single-class exclusions"] == interval["replicates_missing_class"]
                        assert row["Replicates requested"] == interval["replicates_requested"]
        for metric in charts._MODEL_METRICS:
            personal = charts._personalisation_figure(evidence, bank, metric)
            seed_chart = charts._seed_figure(evidence, bank, metric)
            for index, condition in enumerate(_CONDITIONS):
                values = [source["banks"][bank][condition][metric] for source in sources]
                median = float(np.median(values))
                low, high = np.percentile(values, [2.5, 97.5])
                assert personal.data[0].y[index] == pytest.approx(median)
                assert personal.data[0].error_y.arrayminus[index] == pytest.approx(median - low)
                assert personal.data[0].error_y.array[index] == pytest.approx(high - median)
                assert list(seed_chart.data[index].y) == pytest.approx(values)
        for comparison in charts._PERSONALISATION_DELTAS:
            for metric in charts._DELTA_METRICS:
                rows = charts._delta_rows(evidence, bank, "personalisation", "global", comparison, metric)
                figure = charts._delta_figure(rows, metric)
                for index, (row, source) in enumerate(zip(rows, sources)):
                    interval = source["paired_deltas"][bank]["comparisons"][comparison][metric]
                    assert row["Delta"] == interval["point"]
                    assert list(figure.data[index].x) == [interval["lower_95"], interval["upper_95"]]
                    assert figure.data[-1].x[index] == interval["point"]
                    assert row["Replicates used"] == interval["replicates_used"]
                    assert row["Single-class exclusions"] == interval["replicates_missing_class"]
                    assert row["Replicates requested"] == interval["replicates_requested"]
    sizes = charts._checkpoint_size_figure({"siamese_tcn": evidence})
    assert list(sizes.data[0].y) == [
        (root / "round_1" / "global" / "model.pt").stat().st_size for root in roots
    ]
    other_roots, other_paths = _make_runs(roots[0].parent, "bilstm", "bilstm_cnn")
    other = load_evidence(other_roots, other_paths, _SEEDS)
    architecture_data = {"siamese_tcn": evidence, "bilstm_cnn": other}
    for bank in ("bank_a", "bank_b"):
        for condition in _CONDITIONS:
            for metric in charts._MODEL_METRICS:
                figure = charts._architecture_figure(architecture_data, bank, condition, metric)
                expected = float(np.median([
                    source["banks"][bank][condition][metric] for source in sources
                ]))
                assert list(figure.data[0].y) == pytest.approx([expected, 0.5])


def test_presentation_evidence_requires_the_selected_validated_pair(matched_runs, tmp_path: Path) -> None:
    roots, paths = matched_runs
    arguments = (
        tmp_path, "siamese_tcn", roots[0], paths[0], "42,43,44",
        "\n".join(map(str, roots)), "\n".join(map(str, paths)),
    )
    status = evidence_status(*arguments)
    assert status.seed_count == 3
    assert status.evaluation_split == "validation"
    assert status.split_seed == 7
    assert status.identity_protocol == "heldout_sessions_seen_impostor_identities"
    unrelated = evidence_status(
        tmp_path, "siamese_tcn", tmp_path / "other", paths[0], *arguments[4:],
    )
    assert unrelated.seed_count is None
    assert "not in this evidence set" in unrelated.detail
    (roots[1] / "round_1" / "global" / "model.pt").unlink()
    missing = evidence_status(*arguments)
    assert missing.seed_count is None
    assert missing.evaluation_split is None


def test_demonstration_examples_use_only_training_sessions() -> None:
    samples = [
        BiometricSample("bank_a", "target", "z", "training", 30),
        BiometricSample("bank_a", "other", "x", "test", 30),
        BiometricSample("bank_a", "target", "a", "training", 30),
    ]
    examples = demo_examples(samples, "target")
    assert list(examples) == ["Enrolled owner — training example"]
    assert next(iter(examples.values())).session_id == "a"
    assert not demo_examples([samples[1]], "target")


def test_load_evidence_rejects_missing_seed(matched_runs) -> None:
    roots, paths = matched_runs
    with pytest.raises(ValueError, match="one run"):
        load_evidence(roots[:-1], paths[:-1], _SEEDS)


def test_load_evidence_rejects_result_seed_mismatch(matched_runs) -> None:
    roots, paths = matched_runs
    result = json.loads(paths[0].read_text(encoding="utf-8"))
    result["random_seed"] = 44
    paths[0].write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(ValueError, match="metadata does not match"):
        load_evidence(roots, paths, _SEEDS)


def test_load_evidence_rejects_checkpoint_mismatch(matched_runs) -> None:
    roots, paths = matched_runs
    (roots[0] / "round_1" / "global" / "model.pt").write_bytes(b"changed")

    with pytest.raises(ValueError, match="checkpoint"):
        load_evidence(roots, paths, _SEEDS)


@pytest.mark.parametrize(
    ("kind", "value"),
    [("model", 1.01), ("policy", -0.01)],
)
def test_load_evidence_rejects_out_of_range_rates(matched_runs, kind: str, value: float) -> None:
    roots, paths = matched_runs
    result = json.loads(paths[0].read_text(encoding="utf-8"))
    if kind == "model":
        result["banks"]["bank_a"]["global"]["eer"] = value
    else:
        result["policies"]["bank_a"]["global"]["variants"]["similarity_only"][
            "review_rate"
        ] = value
    paths[0].write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(ValueError, match=r"within \[0, 1\]"):
        load_evidence(roots, paths, _SEEDS)


@pytest.mark.parametrize("policy_interval", [False, True])
def test_load_evidence_rejects_reversed_paired_interval(
    matched_runs, policy_interval: bool
) -> None:
    roots, paths = matched_runs
    result = json.loads(paths[0].read_text(encoding="utf-8"))
    if policy_interval:
        interval = result["policies"]["bank_a"]["global"][
            "paired_delta_vs_similarity_only"
        ]["comparisons"]["independent_anomaly"]["f1"]
    else:
        interval = result["paired_deltas"]["bank_a"]["comparisons"][
            "blend_minus_global"
        ]["accuracy"]
    interval["lower_95"] = 0.3
    interval["upper_95"] = 0.2
    paths[0].write_text(json.dumps(result), encoding="utf-8")

    with pytest.raises(ValueError, match="lower bound exceeds upper bound"):
        load_evidence(roots, paths, _SEEDS)


def test_load_evidence_allows_paired_point_outside_percentile_interval(matched_runs) -> None:
    roots, paths = matched_runs
    result = json.loads(paths[0].read_text(encoding="utf-8"))
    interval = result["paired_deltas"]["bank_a"]["comparisons"][
        "blend_minus_global"
    ]["accuracy"]
    interval["point"] = 0.5
    interval["lower_95"] = 0.0
    interval["upper_95"] = 0.2
    paths[0].write_text(json.dumps(result), encoding="utf-8")

    evidence = load_evidence(roots, paths, _SEEDS)

    assert (
        evidence.summary["banks"]["bank_a"]["paired_deltas_by_seed"]["42"]
        ["blend_minus_global"]["accuracy"]["point"]
        == 0.5
    )


@pytest.mark.parametrize("missing", ["result", "run_summary", "checkpoint"])
def test_load_evidence_rejects_missing_artifacts(matched_runs, missing: str) -> None:
    roots, paths = matched_runs
    if missing == "result":
        paths[0].unlink()
    elif missing == "run_summary":
        (roots[0] / "federated_run_summary.json").unlink()
    else:
        (roots[0] / "round_1" / "global" / "model.pt").unlink()

    with pytest.raises((OSError, ValueError)):
        load_evidence(roots, paths, _SEEDS)


def test_architecture_compatibility_reports_limit_on_pairing_claims(tmp_path: Path) -> None:
    left_roots, left_paths = _make_runs(tmp_path, "left", "siamese_tcn")
    right_roots, right_paths = _make_runs(tmp_path, "right", "bilstm_cnn")
    left = load_evidence(left_roots, left_paths, _SEEDS)
    right = load_evidence(right_roots, right_paths, _SEEDS)

    compatible, message = architecture_compatibility(left, right)

    assert compatible
    assert "not proof" in message
    assert "same dataset or sessions" in message


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("initialization_type", "pretrained"),
        ("evaluation_split", "test"),
        ("identity_protocol", "different_protocol"),
        ("blend_alpha", 0.6),
        ("finetune_epochs", 2),
    ],
)
def test_architecture_compatibility_detects_evaluation_metadata_mismatches(
    tmp_path: Path, field: str, value: Any
) -> None:
    left_roots, left_paths = _make_runs(tmp_path, "left", "siamese_tcn")
    right_roots, right_paths = _make_runs(tmp_path, "right", "bilstm_cnn")
    left = load_evidence(left_roots, left_paths, _SEEDS)
    right = load_evidence(right_roots, right_paths, _SEEDS)
    right.summary[field] = value

    compatible, explanation = architecture_compatibility(left, right)

    assert not compatible
    assert field in explanation


def test_architecture_compatibility_requires_equal_seed_sets(tmp_path: Path) -> None:
    left_roots, left_paths = _make_runs(tmp_path, "left", "siamese_tcn")
    right_roots, right_paths = _make_runs(tmp_path, "right", "bilstm_cnn")
    left = load_evidence(left_roots, left_paths, _SEEDS)
    right = load_evidence(right_roots, right_paths, _SEEDS)
    right.seed_results.pop(44)

    compatible, explanation = architecture_compatibility(left, right)

    assert not compatible
    assert "seed set" in explanation


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"bank_a_target_user_id": "different_target"}, "bank_a_target_user_id"),
        ({"bank_b_target_user_id": "different_target"}, "bank_b_target_user_id"),
        ({"split_seed": 8}, "split_seed"),
        ({"heldout_validation_fraction": 0.3}, "heldout_validation_fraction"),
        ({"learning_rate": 0.02}, "learning_rate"),
    ],
)
def test_architecture_compatibility_detects_configuration_mismatches(
    tmp_path: Path, changes: dict[str, Any], message: str
) -> None:
    left_roots, left_paths = _make_runs(tmp_path, "left", "siamese_tcn")
    right_roots, right_paths = _make_runs(
        tmp_path, "right", "bilstm_cnn", config_changes=changes
    )
    left = load_evidence(left_roots, left_paths, _SEEDS)
    right = load_evidence(right_roots, right_paths, _SEEDS)

    compatible, explanation = architecture_compatibility(left, right)

    assert not compatible
    assert message in explanation
    assert "not proof" in explanation


def test_architecture_compatibility_requires_distinct_architectures(
    matched_runs,
) -> None:
    roots, paths = matched_runs
    evidence: EvidenceData = load_evidence(roots, paths, _SEEDS)

    compatible, explanation = architecture_compatibility(evidence, evidence)

    assert not compatible
    assert "distinct architectures" in explanation
