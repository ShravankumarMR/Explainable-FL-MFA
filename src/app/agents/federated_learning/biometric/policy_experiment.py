from __future__ import annotations

from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional

from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationModelConfig,
    MouseAuthenticationTrainingConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.data import MouseAuthenticationDataset
from app.agents.biometric.mouse_authentication.paths import find_project_root, resolve_bank_paths
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.federated_learning.biometric.fl_client import FederatedBiometricClient
from app.agents.federated_learning.biometric.policy import (
    OVERRIDE_VARIANT,
    POLICY_VARIANTS,
    PolicyThresholds,
    apply_policy,
    compute_policy_metrics,
    fit_anomaly_threshold,
    session_quality_score,
)
from app.agents.federated_learning.biometric.secure_aggregation import clamp_batch_norm_variances
from app.agents.federated_learning.biometric.run_artifacts import latest_round as _latest_round
from app.agents.federated_learning.biometric.inference_service import _bank_feature_scalers


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read valid JSON from {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _client_data_bundle(
    *,
    bank_name: str,
    target_user_id: str,
    project_root: Path,
    run_config: dict[str, Any],
    random_seed: int,
    round_index: int,
) -> Any:
    paths = resolve_bank_paths(bank_name=bank_name, project_root=project_root)
    if paths.bank_data_dir.name != bank_name or paths.events_path.parent != paths.bank_data_dir:
        raise RuntimeError(f"Resolved data path is not bank-local for {bank_name}")
    if not paths.events_path.is_file():
        raise FileNotFoundError(f"Mouse events not found for {bank_name}: {paths.events_path}")

    feature_config = MouseSequenceFeatureConfig()
    training_config = MouseAuthenticationTrainingConfig(
        epochs=int(run_config.get("local_epochs", 2)),
        learning_rate=float(run_config.get("learning_rate", 1e-3)),
        weight_decay=float(run_config.get("weight_decay", 1e-4)),
        early_stopping_patience=int(run_config.get("early_stopping_patience", 3)),
        early_stopping_min_delta=float(run_config.get("early_stopping_min_delta", 1e-3)),
        heldout_validation_fraction=run_config.get("heldout_validation_fraction"),
        random_seed=random_seed,
    )
    client = FederatedBiometricClient(
        bank_name=bank_name,
        target_user_id=target_user_id,
        model_type="siamese_tcn",
        feature_config=feature_config,
        bilstm_config=MouseAuthenticationModelConfig(),
        siamese_config=SiameseTCNModelConfig(),
        training_config=training_config,
        project_root=project_root,
    )
    if client.events_path != paths.events_path:
        raise RuntimeError(f"Federated client resolved an unexpected data path for {bank_name}")
    return client._build_data_bundle(
        random_seed=random_seed + round_index,
        split_seed=(
            random_seed if run_config.get("split_seed") is None else int(run_config["split_seed"])
        ),
    )


def _score_bank(
    *,
    bank_name: str,
    target_user_id: str,
    project_root: Path,
    run_root: Path,
    round_index: int,
    random_seed: int,
    quality_threshold: float,
    minimum_quality_events: int,
    run_config: dict[str, Any],
    override_margin: float,
) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray, Any]]]:
    bundle = _client_data_bundle(
        bank_name=bank_name,
        target_user_id=target_user_id,
        project_root=project_root,
        run_config=run_config,
        random_seed=random_seed,
        round_index=round_index,
    )
    if not isinstance(bundle.session_test_loader.dataset, MouseAuthenticationDataset):
        raise TypeError("Expected MouseAuthenticationDataset for policy evaluation")

    round_dir = run_root / f"round_{round_index}"
    model_path = round_dir / "global" / "model.pt"
    threshold_path = round_dir / bank_name / "thresholds.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Global model artifact not found: {model_path}")
    if not threshold_path.is_file():
        raise FileNotFoundError(f"Bank validation threshold artifact not found: {threshold_path}")
    bank_thresholds = _read_json(threshold_path)
    if "preprocessing" in bank_thresholds:
        scalers = _bank_feature_scalers(bank_thresholds, MouseSequenceFeatureConfig())
        if scalers is None:
            raise ValueError(f"Bank preprocessing metadata is missing: {threshold_path}")
        timing_scaler, movement_scaler = scalers
        if any(
            not np.array_equal(expected, actual)
            for expected, actual in (
                (timing_scaler.mean, bundle.timing_scaler.mean),
                (timing_scaler.std, bundle.timing_scaler.std),
                (movement_scaler.mean, bundle.movement_scaler.mean),
                (movement_scaler.std, bundle.movement_scaler.std),
            )
        ):
            raise ValueError(
                f"Bank training data or split no longer matches calibration scalers: {threshold_path}"
            )
    if run_config.get("quality_review_rate") is not None and "event_count_cutoff" not in bank_thresholds:
        raise ValueError(
            f"Quality-review cutoff is missing from the bank-local validation artifact: {threshold_path}"
        )
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    weights = checkpoint.get("model_state_dict", checkpoint)
    weights, clamped_variance_values = clamp_batch_norm_variances(weights)

    feature_config = MouseSequenceFeatureConfig()
    model = SiameseTCNModel(
        input_dim=len(feature_config.all_features),
        config=SiameseTCNModelConfig(),
    )
    model.load_state_dict(weights, strict=True)
    model.eval()

    dataset = bundle.session_test_loader.dataset
    test_sequences = torch.cat((dataset._timing_sequences, dataset._movement_sequences), dim=-1)
    test_lengths = dataset._lengths
    train_sequences = torch.as_tensor(bundle.train_sequences, dtype=torch.float32)
    train_lengths = torch.as_tensor(bundle.train_lengths, dtype=torch.int64)
    train_labels = np.asarray(bundle.train_labels, dtype=np.float32)
    if not np.any(train_labels == 1.0):
        raise ValueError(f"No genuine training sessions available for {bank_name} profile")

    with torch.inference_mode():
        train_embeddings = model.encode(train_sequences, train_lengths)
        test_embeddings = model.encode(test_sequences, test_lengths)
        genuine_train = train_embeddings[torch.as_tensor(train_labels == 1.0)]
        reference = functional.normalize(genuine_train.mean(dim=0, keepdim=True), dim=-1)
        train_distances = torch.clamp(1.0 - torch.sum(genuine_train * reference, dim=-1), min=0.0)
        test_distances = torch.clamp(1.0 - torch.sum(test_embeddings * reference, dim=-1), min=0.0)
        similarity_scores = (torch.sum(test_embeddings * reference, dim=-1) + 1.0) / 2.0
        similarity_scores = similarity_scores.clamp(min=0.0, max=1.0)

    genuine_distances = train_distances.detach().cpu().numpy().astype(np.float64)
    anomaly_distances = test_distances.detach().cpu().numpy().astype(np.float64)
    similarity_values = similarity_scores.detach().cpu().numpy().astype(np.float64)
    anomaly_profile = fit_anomaly_threshold(genuine_distances)
    anomaly_threshold = float(anomaly_profile["threshold"])
    labels = dataset._labels.detach().cpu().numpy().astype(np.float64)
    event_counts = dataset._event_counts.detach().cpu().numpy().astype(np.int64)
    quality_values = np.asarray(
        [
            (
                session_quality_score(
                    int(event_count),
                    minimum_quality_events=int(bank_thresholds["event_count_cutoff"]),
                    quality_threshold=1.0,
                )[0]
                if "event_count_cutoff" in bank_thresholds
                else session_quality_score(
                    int(event_count),
                    minimum_quality_events=minimum_quality_events,
                    quality_threshold=quality_threshold,
                )[0]
            )
            for event_count in event_counts
        ],
        dtype=np.float64,
    )
    similarity_threshold = float(bank_thresholds["decision_threshold"])
    policy_quality_threshold = 1.0 if "event_count_cutoff" in bank_thresholds else quality_threshold
    thresholds = PolicyThresholds(
        similarity=similarity_threshold,
        anomaly=anomaly_threshold,
        quality=policy_quality_threshold,
        override_similarity=min(1.0, similarity_threshold + override_margin),
    )

    results: dict[str, tuple[np.ndarray, np.ndarray, Any]] = {}
    metrics: dict[str, Any] = {}
    for variant in (*POLICY_VARIANTS, OVERRIDE_VARIANT):
        policy_result = apply_policy(
            similarity_values,
            anomaly_distances,
            quality_values,
            thresholds=thresholds,
            variant=variant,
        )
        results[variant] = (labels, similarity_values, policy_result)
        metrics[variant] = compute_policy_metrics(labels, similarity_values, policy_result)

    # Keep the profile and policy thresholds in memory for this bank only.
    validation_event_counts = (
        bundle.session_val_loader.dataset._event_counts.detach().cpu().numpy().astype(np.int64)
    )
    quality_review_calibration = {
        "source": "bank_validation_artifact" if "event_count_cutoff" in bank_thresholds else "legacy_fixed",
        "validation_session_count": int(
            bank_thresholds.get("validation_session_count", validation_event_counts.size)
        ),
        "validation_review_count": int(
            bank_thresholds.get(
                "validation_review_count",
                np.sum(validation_event_counts < minimum_quality_events * quality_threshold),
            )
        ),
        "validation_review_rate": float(
            bank_thresholds.get(
                "validation_review_rate",
                np.mean(validation_event_counts < minimum_quality_events * quality_threshold),
            )
        ),
        "target_review_rate": bank_thresholds.get("target_review_rate"),
    }

    return (
        {
            "model_diagnostics": {
                "batch_norm_variance_values_clamped": clamped_variance_values,
            },
            "quality_review_calibration": quality_review_calibration,
            "metrics": metrics,
        },
        results,
    )


def _public_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "session_count",
        "genuine_count",
        "impostor_count",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "far",
        "frr",
        "similarity_eer",
        "similarity_eer_threshold",
        "similarity_roc_auc",
        "action_counts",
        "review_rate",
        "coverage",
        "confidence_intervals_95",
        "outlier_precision",
        "outlier_recall",
        "outlier_metrics_note",
    }
    return {key: value for key, value in metrics.items() if key in allowed}


def _public_bank_result(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "model_diagnostics": payload["model_diagnostics"],
        "quality_review_calibration": payload["quality_review_calibration"],
        "metrics": {
            variant: _public_metrics(values)
            for variant, values in payload["metrics"].items()
        },
    }


def _paired_metric_deltas(
    labels: np.ndarray,
    results: dict[str, Any],
) -> dict[str, Any]:
    if labels.size < 20:
        return {
            variant: None
            for variant in (*POLICY_VARIANTS[1:], OVERRIDE_VARIANT)
        }
    rng = np.random.default_rng(42)
    sample_indices = rng.integers(0, labels.size, size=(500, labels.size))
    sampled_labels = labels[sample_indices]
    baseline = results["similarity_only"].accepted[sample_indices]
    baseline_rates = _bootstrap_rates(sampled_labels, baseline)
    deltas: dict[str, Any] = {}
    for variant in (*POLICY_VARIANTS[1:], OVERRIDE_VARIANT):
        candidate = results[variant].accepted[sample_indices]
        candidate_rates = _bootstrap_rates(sampled_labels, candidate)
        delta_payload: dict[str, Any] = {}
        for metric in ("f1", "far", "frr"):
            delta = candidate_rates[metric] - baseline_rates[metric]
            point = float(
                _metric_values(labels, results[variant].accepted)[metric]
                - _metric_values(labels, results["similarity_only"].accepted)[metric]
            )
            delta_payload[metric] = {
                "delta": point,
                "lower_95": float(np.quantile(delta, 0.025)),
                "upper_95": float(np.quantile(delta, 0.975)),
                "method": "paired_session_bootstrap",
                "replicates": 500,
            }
        deltas[variant] = delta_payload
    return deltas


def _bootstrap_rates(sampled_labels: np.ndarray, sampled_predictions: np.ndarray) -> dict[str, np.ndarray]:
    tp = np.sum((sampled_labels == 1) & sampled_predictions, axis=1)
    tn = np.sum((sampled_labels == 0) & ~sampled_predictions, axis=1)
    fp = np.sum((sampled_labels == 0) & sampled_predictions, axis=1)
    fn = np.sum((sampled_labels == 1) & ~sampled_predictions, axis=1)
    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=np.float64), where=(tp + fn) > 0)
    f1 = np.divide(
        2.0 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    return {
        "f1": f1,
        "far": np.divide(fp, fp + tn, out=np.zeros_like(precision), where=(fp + tn) > 0),
        "frr": np.divide(fn, fn + tp, out=np.zeros_like(precision), where=(fn + tp) > 0),
    }


def _metric_values(labels: np.ndarray, accepted: np.ndarray) -> dict[str, float]:
    tp = float(np.sum((labels == 1.0) & accepted))
    tn = float(np.sum((labels == 0.0) & ~accepted))
    fp = float(np.sum((labels == 0.0) & accepted))
    fn = float(np.sum((labels == 1.0) & ~accepted))
    precision = tp / (tp + fp) if tp + fp > 0.0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0.0 else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall > 0.0 else 0.0
    return {
        "f1": f1,
        "far": fp / (fp + tn) if fp + tn > 0.0 else 0.0,
        "frr": fn / (fn + tp) if fn + tp > 0.0 else 0.0,
    }


def run_policy_experiment(
    *,
    run_root: Path,
    output_root: Path,
    project_root: Path | None = None,
    quality_threshold: float = 0.75,
    minimum_quality_events: int = 16,
    override_margin: float = 0.15,
) -> dict[str, Any]:
    root = project_root or find_project_root(Path(__file__))
    resolved_run_root = run_root if run_root.is_absolute() else root / run_root
    resolved_run_root = resolved_run_root.resolve()
    summary = _read_json(resolved_run_root / "federated_run_summary.json")
    config = summary.get("config", {})
    if config.get("model_type") != "siamese_tcn":
        raise ValueError("Policy comparison currently requires a siamese_tcn federated run")
    random_seed = int(config.get("random_seed", 42))
    round_index = _latest_round(resolved_run_root)
    resolved_output_root = output_root if output_root.is_absolute() else root / output_root
    resolved_output_root = resolved_output_root.resolve()
    resolved_output_root.mkdir(parents=True, exist_ok=True)

    bank_results: dict[str, Any] = {}
    bank_arrays: dict[str, dict[str, tuple[np.ndarray, np.ndarray, Any]]] = {}
    for bank_name in ("bank_a", "bank_b"):
        target_user_id = config.get(f"{bank_name}_target_user_id")
        if target_user_id is None:
            paths = resolve_bank_paths(bank_name=bank_name, project_root=root)
            events = pd.read_csv(paths.events_path, usecols=["user_id"])
            users = sorted(events["user_id"].astype(str).unique())
            if not users:
                raise ValueError(f"No users found in {paths.events_path}")
            target_user_id = users[0]
        payload, scored = _score_bank(
            bank_name=bank_name,
            target_user_id=str(target_user_id),
            project_root=root,
            run_root=resolved_run_root,
            round_index=round_index,
            random_seed=random_seed,
            quality_threshold=quality_threshold,
            minimum_quality_events=minimum_quality_events,
            run_config=config,
            override_margin=override_margin,
        )
        bank_results[bank_name] = payload
        bank_arrays[bank_name] = scored

    combined_metrics: dict[str, Any] = {}
    combined_policy_results: dict[str, Any] = {}
    combined_labels: np.ndarray | None = None
    for variant in (*POLICY_VARIANTS, OVERRIDE_VARIANT):
        labels = np.concatenate([bank_arrays[bank][variant][0] for bank in ("bank_a", "bank_b")])
        combined_labels = labels
        scores = np.concatenate([bank_arrays[bank][variant][1] for bank in ("bank_a", "bank_b")])
        results = [
            bank_arrays[bank][variant][2]
            for bank in ("bank_a", "bank_b")
        ]
        combined_policy = type(results[0])(
            actions=tuple(action for result in results for action in result.actions),
            accepted=np.concatenate([result.accepted for result in results]),
            anomalous=np.concatenate([result.anomalous for result in results]),
            low_quality=np.concatenate([result.low_quality for result in results]),
        )
        combined_metrics[variant] = _public_metrics(
            compute_policy_metrics(labels, scores, combined_policy)
        )
        combined_policy_results[variant] = combined_policy

    if combined_labels is None:
        raise RuntimeError("No policy results were collected")

    artifact = {
        "schema_version": 1,
        "experiment": {
            "run_root": str(resolved_run_root),
            "round": round_index,
            "model_type": "siamese_tcn",
            "random_seed": random_seed,
            "heldout_validation_fraction": config.get("heldout_validation_fraction"),
            "quality_review_rate": config.get("quality_review_rate"),
            "override_margin": override_margin,
            "identity_protocol": {
                "target_sessions_split_by_session": True,
                "validation_test_impostor_identities_disjoint": True,
                "train_test_impostor_identity_disjointness_enforced": False,
                "scope": (
                    "Held-out validation and final-test impostor identities are "
                    "disjoint; identity separation from training is not enforced."
                ),
            },
            "threshold_source": "bank validation artifacts",
            "profile_source": "bank-local genuine training sessions",
            "outlier_ground_truth_available": False,
        },
        "results": {
            bank: _public_bank_result(payload)
            for bank, payload in bank_results.items()
        },
        "combined_metrics": combined_metrics,
        "paired_deltas_vs_similarity_only": _paired_metric_deltas(
            combined_labels,
            combined_policy_results,
        ),
    }
    output_path = resolved_output_root / "policy_comparison.json"
    output_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    return artifact


def _parse_args(argv: list[str] | None) -> Namespace:
    parser = ArgumentParser(
        description="Compare biometric similarity, local anomaly, and three-signal policies"
    )
    parser.add_argument("--run-root", required=True, help="Existing Siamese-TCN FL run output root")
    parser.add_argument(
        "--output-root",
        default="outputs/biometric_policy_evaluation",
        help="Directory for aggregate policy comparison metrics",
    )
    parser.add_argument("--quality-threshold", type=float, default=0.75)
    parser.add_argument("--minimum-quality-events", type=int, default=16)
    parser.add_argument("--override-margin", type=float, default=0.15)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not 0.0 <= args.quality_threshold <= 1.0:
        raise ValueError("--quality-threshold must be in [0, 1]")
    if args.minimum_quality_events < 1:
        raise ValueError("--minimum-quality-events must be positive")
    if not 0.0 < args.override_margin <= 1.0:
        raise ValueError("--override-margin must be in (0, 1]")
    result = run_policy_experiment(
        run_root=Path(args.run_root),
        output_root=Path(args.output_root),
        quality_threshold=args.quality_threshold,
        minimum_quality_events=args.minimum_quality_events,
        override_margin=args.override_margin,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
