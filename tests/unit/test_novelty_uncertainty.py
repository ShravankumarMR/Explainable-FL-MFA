from __future__ import annotations

import numpy as np
import pytest

from app.agents.federated_learning.biometric.uncertainty import (
    bootstrap_paired_interval,
    summarize_seed_estimates,
)
from app.agents.federated_learning.biometric.novelty_experiment import aggregate_seed_metrics


def test_paired_bootstrap_uses_full_sample_and_paired_percentiles() -> None:
    labels = np.tile([0, 1], 10)
    baseline = np.arange(20, dtype=float) / 20
    candidate = baseline + (np.arange(20, dtype=float) / 20) ** 2
    estimate = bootstrap_paired_interval(
        lambda indices: baseline[indices].mean(),
        lambda indices: candidate[indices].mean(),
        labels,
        replicates=100,
        random_seed=17,
    )
    samples = np.random.default_rng(17).integers(0, 20, size=(100, 20))
    expected = (candidate[samples] - baseline[samples]).mean(axis=1)
    assert estimate.point == pytest.approx((candidate - baseline).mean())
    assert estimate.lower_95 == pytest.approx(np.quantile(expected, 0.025))
    assert estimate.upper_95 == pytest.approx(np.quantile(expected, 0.975))
    assert estimate.to_dict()["replicates_used"] == 100


def test_bootstrap_discloses_missing_class_replicates() -> None:
    labels = np.array([1] + [0] * 19)

    def positive_rate(indices: np.ndarray) -> float:
        selected = labels[indices]
        assert len(np.unique(selected)) == 2
        return float(selected.mean())

    estimate = bootstrap_paired_interval(
        lambda indices: 0.0, positive_rate, labels, replicates=100, random_seed=3
    )
    samples = np.random.default_rng(3).integers(0, 20, size=(100, 20))
    retained = samples[np.any(samples == 0, axis=1)]
    metadata = estimate.to_dict()
    assert estimate.point == pytest.approx(0.05)
    assert metadata["replicates_missing_class"] == 100 - len(retained)
    assert metadata["replicates_used"] == len(retained)
    assert metadata["replicates_requested"] == 100
    assert metadata["method"] == "paired_session_bootstrap_conditional_on_classes"
    assert estimate.lower_95 == pytest.approx(np.quantile(labels[retained].mean(axis=1), 0.025))
    assert estimate.upper_95 == pytest.approx(np.quantile(labels[retained].mean(axis=1), 0.975))


@pytest.mark.parametrize("labels", [np.zeros(20), np.ones(20)])
def test_bootstrap_rejects_missing_original_class(labels: np.ndarray) -> None:
    with pytest.raises(ValueError, match="both.*classes"):
        bootstrap_paired_interval(lambda _: 0.0, lambda _: 1.0, labels)


def test_bootstrap_does_not_hide_nonfinite_metrics() -> None:
    labels = np.tile([0, 1], 10)
    with pytest.raises(FloatingPointError, match="non-finite"):
        bootstrap_paired_interval(lambda _: 0.0, lambda _: float("nan"), labels)


def test_bootstrap_does_not_hide_nonfinite_resampled_metrics() -> None:
    labels = np.tile([0, 1], 10)

    def metric(indices: np.ndarray) -> float:
        return 0.0 if np.array_equal(indices, np.arange(20)) else float("nan")

    with pytest.raises(FloatingPointError, match="non-finite"):
        bootstrap_paired_interval(lambda _: 0.0, metric, labels, replicates=100)


@pytest.mark.parametrize(
    ("labels", "replicates"),
    [(np.tile([0, 1], 9), 100), (np.tile([0, 2], 10), 100), (np.tile([0, 1], 10), 99)],
)
def test_invalid_bootstrap_inputs_are_rejected(labels: np.ndarray, replicates: int) -> None:
    with pytest.raises(ValueError):
        bootstrap_paired_interval(
            lambda _: 0.0, lambda _: 0.0, labels, replicates=replicates
        )


def test_seed_spread_is_not_a_confidence_interval() -> None:
    summary = summarize_seed_estimates([1.0, 2.0, 9.0, 10.0])
    payload = summary.to_dict()
    assert summary.point == 5.5
    assert summary.lower_95 == pytest.approx(np.quantile([1, 2, 9, 10], 0.025))
    assert payload["spread_lower_95"] == summary.lower_95
    assert payload["spread_upper_95"] == summary.upper_95
    assert payload["method"] == "empirical_seed_percentiles"
    assert payload["seed_count"] == 4
    assert "lower_95" not in payload and "upper_95" not in payload


def test_single_seed_has_no_spread_estimate() -> None:
    summary = summarize_seed_estimates([0.3])
    assert summary.point == 0.3
    assert summary.lower_95 is None and summary.upper_95 is None
    assert summary.to_dict()["spread_lower_95"] is None
    assert summary.to_dict()["spread_upper_95"] is None
    aggregate = aggregate_seed_metrics([{"eer": 0.3}], ["eer"])["eer"]
    assert aggregate["seed_count"] == 1
    assert aggregate["spread_lower_95"] is None


@pytest.mark.parametrize("values", [[], [float("inf")], [float("nan")]])
def test_invalid_seed_estimates_are_rejected(values: list[float]) -> None:
    with pytest.raises(ValueError):
        summarize_seed_estimates(values)
