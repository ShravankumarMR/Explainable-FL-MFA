from __future__ import annotations

import numpy as np
import pytest
import torch

from app.agents.federated_learning.biometric.anomaly import (
    fit_independent_anomaly_threshold,
    fit_independent_anomaly_model,
    score_independent_anomaly,
)
from app.agents.federated_learning.biometric.personalization import (
    personalize_model,
    select_adaptive_blend_alpha,
)
from app.agents.federated_learning.biometric.policy import PolicyThresholds, apply_policy
from app.agents.federated_learning.biometric.uncertainty import (
    bootstrap_paired_interval,
    summarize_seed_estimates,
)
from app.agents.federated_learning.biometric.novelty_experiment import (
    NoveltyExperimentConfig,
    aggregate_seed_metrics,
    build_novelty_manifest,
)


def test_independent_anomaly_threshold_is_validation_fitted() -> None:
    payload = fit_independent_anomaly_threshold(
        np.array([0.1, 0.2, 0.15, 0.18]),
        np.array([0.12, 0.14, 0.13, 0.8]),
    )
    assert payload["method"] == "validation_genuine_mad_v1"
    assert payload["threshold"] > payload["validation_median"]
    assert payload["training_sample_count"] == 4
    assert payload["validation_sample_count"] == 4


def test_independent_anomaly_model_scores_finite_non_negative_sequences() -> None:
    torch.manual_seed(7)
    genuine = torch.randn(12, 8, 3)
    validation = torch.randn(6, 8, 3)
    lengths = torch.tensor([8, 7, 8, 6, 8, 5, 8, 7, 8, 6, 8, 7])
    validation_lengths = torch.tensor([8, 7, 8, 6, 8, 5])

    artifact = fit_independent_anomaly_model(
        genuine,
        lengths,
        validation,
        validation_lengths,
        epochs=2,
        hidden_dim=8,
        random_seed=7,
    )
    assert artifact.threshold >= 0.0
    scores = score_independent_anomaly(
        __import__(
            "app.agents.federated_learning.biometric.anomaly",
            fromlist=["load_independent_anomaly_model"],
        ).load_independent_anomaly_model(
            input_dim=3,
            state_dict=artifact.model_state_dict,
            hidden_dim=8,
        ),
        validation,
        validation_lengths,
    )
    assert scores.shape == (6,)
    assert np.isfinite(scores).all()
    assert np.all(scores >= 0.0)


def test_personalization_blend_preserves_shared_and_local_state() -> None:
    global_weights = {"weight": torch.tensor([1.0, 1.0])}
    local_weights = {"weight": torch.tensor([3.0, 3.0])}
    blended = personalize_model(global_weights, local_weights, alpha=0.25)
    torch.testing.assert_close(blended["weight"], torch.tensor([2.5, 2.5]))
    assert torch.equal(global_weights["weight"], torch.tensor([1.0, 1.0]))
    assert torch.equal(local_weights["weight"], torch.tensor([3.0, 3.0]))


def test_adaptive_personalization_selects_validation_minimum() -> None:
    candidate_metrics = {
        1.0: {"eer": 0.30},
        0.7: {"eer": 0.22},
        0.3: {"eer": 0.25},
    }
    assert select_adaptive_blend_alpha(candidate_metrics) == 0.7


def test_seed_summary_and_paired_bootstrap_are_reported() -> None:
    seed_interval = summarize_seed_estimates([0.20, 0.21, 0.19])
    assert seed_interval.lower_95 <= seed_interval.point <= seed_interval.upper_95

    labels = np.array([1] * 30 + [0] * 30)
    rng = np.random.default_rng(42)
    baseline_predictions = rng.random(60)
    candidate_predictions = np.clip(baseline_predictions + 0.02, 0.0, 1.0)

    def metric(values: np.ndarray, predictions: np.ndarray) -> float:
        selected = labels[values]
        predicted = predictions[values]
        accepted = predicted >= 0.5
        genuine = selected == 1
        impostor = selected == 0
        far = float(np.mean(accepted[impostor])) if np.any(impostor) else 0.0
        frr = float(np.mean(~accepted[genuine])) if np.any(genuine) else 0.0
        return far + frr

    paired = bootstrap_paired_interval(
        lambda indices: metric(indices, baseline_predictions),
        lambda indices: metric(indices, candidate_predictions),
        labels,
        replicates=200,
    )
    assert paired.lower_95 <= paired.upper_95


def test_independent_anomaly_policy_variant_is_distinct_from_legacy_variant() -> None:
    legacy = apply_policy(
        np.array([0.9]),
        np.array([0.1]),
        np.array([1.0]),
        thresholds=PolicyThresholds(similarity=0.7, anomaly=0.5),
        variant="similarity_anomaly",
    )
    independent = apply_policy(
        np.array([0.9]),
        np.array([0.9]),
        np.array([1.0]),
        thresholds=PolicyThresholds(similarity=0.7, anomaly=0.5),
        variant="independent_anomaly",
    )
    assert legacy.actions == ("allow",)
    assert independent.actions == ("trigger_mfa",)


def test_novelty_manifest_and_seed_aggregation() -> None:
    config = NoveltyExperimentConfig(
        architecture="siamese_tcn",
        model_seeds=(42, 43, 44),
        split_seeds=(42,),
        personalisation_conditions=("global", "blend", "finetune"),
    )
    manifest = build_novelty_manifest(config)
    assert manifest["identity_protocol"] == "corrected_heldout_validation"
    assert manifest["unseen_impostor_claim"] is False
    summary = aggregate_seed_metrics(
        [{"eer": 0.20, "far": 0.10}, {"eer": 0.22, "far": 0.12}],
        ("eer", "far"),
    )
    assert summary["eer"]["seed_count"] == 2
