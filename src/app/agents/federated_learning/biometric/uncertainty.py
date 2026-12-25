from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np


@dataclass(frozen=True)
class IntervalEstimate:
    """Percentile confidence interval for a paired-session bootstrap."""

    point: float
    lower_95: float
    upper_95: float
    replicates_requested: int | None = None
    replicates_used: int | None = None
    replicates_missing_class: int | None = None
    method: str = "paired_session_bootstrap_conditional_on_classes"

    def to_dict(self) -> dict[str, float | int | str | None]:
        return {
            "point": float(self.point),
            "lower_95": float(self.lower_95),
            "upper_95": float(self.upper_95),
            "replicates_requested": self.replicates_requested,
            "replicates_used": self.replicates_used,
            "replicates_missing_class": self.replicates_missing_class,
            "method": self.method,
        }


@dataclass(frozen=True)
class SeedSpreadEstimate:
    """Median and empirical central 95% seed spread, not a confidence interval.

    The lower_95 and upper_95 attributes are retained for existing callers.
    A single seed has no estimable spread, represented by None.
    """

    point: float
    lower_95: float | None
    upper_95: float | None
    seed_count: int

    def to_dict(self) -> dict[str, float | int | str | None]:
        return {
            "point": self.point,
            "spread_lower_95": self.lower_95,
            "spread_upper_95": self.upper_95,
            "seed_count": self.seed_count,
            "method": "empirical_seed_percentiles",
        }


def bootstrap_paired_interval(
    baseline_metric: Callable[[np.ndarray], float],
    candidate_metric: Callable[[np.ndarray], float],
    labels: np.ndarray,
    *,
    replicates: int = 500,
    random_seed: int = 42,
) -> IntervalEstimate:
    """Bootstrap candidate minus baseline using the same indices for both.

    Labels must contain both binary classes. Replicates missing either class
    are excluded and counted; the resulting interval is conditional on both
    classes being present, which can matter for imbalanced samples.
    """
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size < 20:
        raise ValueError("At least 20 paired sessions are required")
    if not np.isin(labels, [0, 1]).all() or np.unique(labels).size != 2:
        raise ValueError("Labels must contain both binary classes 0 and 1")
    if replicates < 100:
        raise ValueError("At least 100 bootstrap replicates are required")

    full_indices = np.arange(labels.size)
    point = float(candidate_metric(full_indices) - baseline_metric(full_indices))
    if not np.isfinite(point):
        raise FloatingPointError("Full-sample paired metric produced a non-finite delta")

    rng = np.random.default_rng(random_seed)
    indices = rng.integers(0, labels.size, size=(replicates, labels.size))
    deltas: list[float] = []
    missing_class = 0
    for sample_indices in indices:
        if np.unique(labels[sample_indices]).size != 2:
            missing_class += 1
            continue
        deltas.append(
            float(candidate_metric(sample_indices) - baseline_metric(sample_indices))
        )
    values = np.asarray(deltas, dtype=np.float64)
    if not np.isfinite(values).all():
        raise FloatingPointError("Paired bootstrap produced non-finite deltas")
    if values.size < 2:
        raise ValueError("Fewer than two bootstrap replicates contain both classes")
    return IntervalEstimate(
        point=point,
        lower_95=float(np.quantile(values, 0.025)),
        upper_95=float(np.quantile(values, 0.975)),
        replicates_requested=replicates,
        replicates_used=int(values.size),
        replicates_missing_class=missing_class,
    )


def summarize_seed_estimates(values: Iterable[float]) -> SeedSpreadEstimate:
    """Summarize observed seed-to-seed variation, not inferential uncertainty."""
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        raise ValueError("At least one seed estimate is required")
    if not np.isfinite(array).all():
        raise ValueError("Seed estimates must be finite")
    if array.size == 1:
        return SeedSpreadEstimate(
            point=float(array[0]), lower_95=None, upper_95=None, seed_count=1
        )
    return SeedSpreadEstimate(
        point=float(np.median(array)),
        lower_95=float(np.quantile(array, 0.025)),
        upper_95=float(np.quantile(array, 0.975)),
        seed_count=int(array.size),
    )
