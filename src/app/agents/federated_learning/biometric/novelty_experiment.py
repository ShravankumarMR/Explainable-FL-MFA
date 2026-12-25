from __future__ import annotations

from dataclasses import asdict, dataclass
from argparse import ArgumentParser
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

from app.agents.federated_learning.biometric.uncertainty import summarize_seed_estimates


@dataclass(frozen=True)
class NoveltyExperimentConfig:
    architecture: str
    model_seeds: tuple[int, ...]
    split_seeds: tuple[int, ...]
    personalisation_conditions: tuple[str, ...]
    independent_anomaly_enabled: bool = True
    bootstrap_replicates: int = 500

    def validate(self) -> None:
        if self.architecture not in {"siamese_tcn", "bilstm_cnn"}:
            raise ValueError("architecture must be siamese_tcn or bilstm_cnn")
        if len(set(self.model_seeds)) != len(self.model_seeds) or not self.model_seeds:
            raise ValueError("model_seeds must be a non-empty set")
        if len(set(self.split_seeds)) != len(self.split_seeds) or not self.split_seeds:
            raise ValueError("split_seeds must be a non-empty set")
        allowed = {"global", "blend", "finetune", "adaptive"}
        if not self.personalisation_conditions or not set(self.personalisation_conditions).issubset(allowed):
            raise ValueError("Unsupported personalisation condition")
        if not 100 <= self.bootstrap_replicates <= 10000:
            raise ValueError("bootstrap_replicates must be between 100 and 10000")


def build_novelty_manifest(config: NoveltyExperimentConfig) -> dict[str, object]:
    config.validate()
    return {
        "experiment": "independent_anomaly_personalisation_uncertainty",
        "status": "planned",
        "scope": ["independent_anomaly", "bank_personalisation", "uncertainty"],
        "configuration": asdict(config),
        "identity_protocol": "corrected_heldout_validation",
        "unseen_impostor_claim": False,
    }


def aggregate_seed_metrics(
    seed_metrics: Iterable[Mapping[str, float]],
    metric_names: Iterable[str],
) -> dict[str, dict[str, float | int | str | None]]:
    records = list(seed_metrics)
    names = tuple(metric_names)
    if not records:
        raise ValueError("At least one completed seed result is required")
    missing = [
        name
        for name in names
        if any(name not in record for record in records)
    ]
    if missing:
        raise ValueError(f"Missing metrics in completed seed results: {missing}")
    return {
        name: {
            **summarize_seed_estimates(
                float(record[name]) for record in records
            ).to_dict(),
            "seed_count": len(records),
        }
        for name in names
    }


def write_novelty_summary(
    path: Path,
    *,
    config: NoveltyExperimentConfig,
    seed_metrics: Iterable[Mapping[str, Mapping[str, float]]],
) -> dict[str, object]:
    records = list(seed_metrics)
    if not records:
        raise ValueError("At least one seed result is required")
    allowed_conditions = set(config.personalisation_conditions)
    allowed_metrics = {
        "accuracy", "precision", "recall", "f1", "far", "frr", "eer", "roc_auc",
        "review_rate", "coverage", "mfa_rate", "session_count", "genuine_count",
        "impostor_count",
    }
    for record in records:
        if not record or not set(record).issubset(allowed_conditions):
            raise ValueError("Seed result contains an unsupported personalisation condition")
        for metrics in record.values():
            if not metrics or not set(metrics).issubset(allowed_metrics):
                raise ValueError("Seed result contains unsupported or private metrics")
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) for value in metrics.values()):
                raise ValueError("Public seed metrics must be finite numbers")
    summary = {
        "manifest": build_novelty_manifest(config),
        "results": records,
        "artifact_policy": {
            "public": "aggregate_metrics_and_intervals_only",
            "bank_private": [
                "thresholds",
                "feature_scalers",
                "anomaly_profiles",
                "raw_session_ids",
            ],
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_csv_ints(value: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not values:
        raise ValueError("Expected at least one integer")
    return values


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description="Create a biometric novelty experiment manifest")
    parser.add_argument("--architecture", choices=["siamese_tcn", "bilstm_cnn"], required=True)
    parser.add_argument("--model-seeds", default="42,43,44")
    parser.add_argument("--split-seeds", default="42")
    parser.add_argument(
        "--personalisation",
        default="global,blend,finetune",
        help="Comma-separated: global,blend,finetune,adaptive",
    )
    parser.add_argument("--output", default="outputs/biometric_novelty_comparison/manifest.json")
    parser.add_argument("--bootstrap-replicates", type=int, default=500)
    args = parser.parse_args(argv)
    config = NoveltyExperimentConfig(
        architecture=args.architecture,
        model_seeds=_parse_csv_ints(args.model_seeds),
        split_seeds=_parse_csv_ints(args.split_seeds),
        personalisation_conditions=tuple(
            item.strip() for item in args.personalisation.split(",") if item.strip()
        ),
        bootstrap_replicates=args.bootstrap_replicates,
    )
    manifest = build_novelty_manifest(config)
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
