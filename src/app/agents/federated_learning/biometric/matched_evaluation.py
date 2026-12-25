"""Evaluate final global and bank-personalized models on matched splits.

The source run must record explicit target IDs and bank-local preprocessing.
Thresholds and individual scores remain in memory. This is not a provenance
or privacy guarantee: existing run artifacts do not contain dataset hashes.
"""
from __future__ import annotations

from argparse import ArgumentParser
from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import SequentialSampler

from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationModelConfig,
    MouseAuthenticationTrainingConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.paths import find_project_root, resolve_bank_paths
from app.agents.federated_learning.biometric.evaluation import calibrate_bank_threshold, evaluate_model_split
from app.agents.federated_learning.biometric.fedavg_server import initialize_global_model
from app.agents.federated_learning.biometric.fl_client import FederatedBiometricClient
from app.agents.federated_learning.biometric.fl_trainer import _seed_everything
from app.agents.federated_learning.biometric.inference_service import _bank_feature_scalers
from app.agents.federated_learning.biometric.personalization import finetune_local_model, personalize_model
from app.agents.federated_learning.biometric.policy import (
    PolicyThresholds,
    apply_policy,
    fit_quality_event_count_cutoff,
)
from app.agents.federated_learning.biometric.run_artifacts import latest_round
from app.agents.federated_learning.biometric.uncertainty import bootstrap_paired_interval

_BANKS = ("bank_a", "bank_b")
_METRICS = ("loss", "accuracy", "precision", "recall", "f1", "roc_auc", "eer", "far", "frr")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scaler_sha256(bundle: Any) -> str:
    payload = {
        "timing_mean": np.asarray(bundle.timing_scaler.mean, dtype=np.float32).tolist(),
        "timing_std": np.asarray(bundle.timing_scaler.std, dtype=np.float32).tolist(),
        "movement_mean": np.asarray(bundle.movement_scaler.mean, dtype=np.float32).tolist(),
        "movement_std": np.asarray(bundle.movement_scaler.std, dtype=np.float32).tolist(),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _state_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        value = state_dict[name].detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return result


def _check_run(summary: dict[str, Any], targets: dict[str, str], final_test: bool) -> dict[str, Any]:
    config = summary.get("config")
    transfer = summary.get("transfer_learning")
    if not isinstance(config, dict) or not isinstance(transfer, dict):
        raise ValueError("Run is missing config or initialization metadata")
    initialization = summary.get("initialization_type")
    if initialization not in ("random", "pretrained") or transfer.get("initialization_type") != initialization:
        raise ValueError("Inconsistent or missing initialization type")
    checkpoint = config.get("pretrained_checkpoint")
    if initialization == "random":
        if transfer.get("enabled") is not False or checkpoint:
            raise ValueError("Random initialization metadata is inconsistent")
    elif (transfer.get("enabled") is not True or not checkpoint or not transfer.get("path")
          or transfer.get("model_type") != config.get("model_type")
          or transfer.get("missing_keys") != [] or transfer.get("unexpected_keys") != []):
        raise ValueError("Pretrained initialization requires consistent explicit checkpoint metadata")
    if config.get("model_type") not in ("bilstm_cnn", "siamese_tcn"):
        raise ValueError("Unsupported or missing model type")
    heldout_fraction = config.get("heldout_validation_fraction")
    if not isinstance(heldout_fraction, (int, float)) or not 0 < heldout_fraction < 1:
        raise ValueError("A recorded heldout_validation_fraction in (0,1) is required")
    for bank in _BANKS:
        recorded = config.get(f"{bank}_target_user_id")
        if not isinstance(targets.get(bank), str) or not targets[bank] or recorded != targets[bank]:
            raise ValueError(f"Explicit {bank} target must match the recorded run configuration")
    if targets["bank_a"] == targets["bank_b"]:
        raise ValueError("Bank targets must be distinct")
    rounds = summary.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("Run has no completed rounds")
    if any(not isinstance(item, dict) or type(item.get("round")) is not int
           or item["round"] < 1 or not isinstance(item.get("banks"), dict)
           or any(not isinstance(bank, dict) for bank in item["banks"].values())
           for item in rounds):
        raise ValueError("Invalid completed round history")
    if len({item["round"] for item in rounds}) != len(rounds):
        raise ValueError("Duplicate completed rounds in summary")
    test_recorded = any(
        "test_global_model" in bank_metrics or "test" in bank_metrics
        for item in rounds if isinstance(item, dict)
        for bank_metrics in item.get("banks", {}).values() if isinstance(bank_metrics, dict)
    )
    if final_test and (config.get("evaluate_test_each_round") is not False or test_recorded):
        raise ValueError("Final test requires a run with test evaluation disabled for every round")
    return config


def _load_weights(path: Path, round_index: int, model: torch.nn.Module) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("round") != round_index:
        raise ValueError(f"Checkpoint round mismatch: {path}")
    weights = checkpoint.get("model_state_dict")
    if not isinstance(weights, dict):
        raise ValueError(f"Missing model state: {path}")
    expected = model.state_dict()
    if weights.keys() != expected.keys():
        raise ValueError(f"Checkpoint keys do not match model: {path}")
    for name, value in weights.items():
        if (not isinstance(value, torch.Tensor) or value.shape != expected[name].shape
                or value.dtype != expected[name].dtype or not torch.isfinite(value).all()
                or (name.endswith("running_var") and torch.any(value < 0))):
            raise ValueError(f"Invalid checkpoint tensor {name}: {path}")
    model.load_state_dict(weights, strict=True)
    return {name: value.detach().clone() for name, value in weights.items()}


def _verify_bundle(bundle: Any, artifact: dict[str, Any], *, bank: str, round_index: int,
                   features: MouseSequenceFeatureConfig, training: MouseAuthenticationTrainingConfig) -> None:
    if artifact.get("bank") != bank or artifact.get("round") != round_index or artifact.get("calibration_split") != "validation":
        raise ValueError(f"Invalid {bank} calibration artifact")
    scalers = _bank_feature_scalers(artifact, features)
    if scalers is None:
        raise ValueError(f"Missing {bank} training scalers")
    metadata = artifact["preprocessing"]
    expected_seed = training.random_seed if training.split_seed is None else training.split_seed
    if (metadata.get("split_seed") != expected_seed
            or metadata.get("validation_fraction") != training.validation_fraction
            or metadata.get("heldout_validation_fraction") != training.heldout_validation_fraction):
        raise ValueError(f"{bank} split metadata differs from the run")
    for actual, expected in zip((bundle.timing_scaler, bundle.movement_scaler), scalers):
        if not np.array_equal(actual.mean, expected.mean) or not np.array_equal(actual.std, expected.std):
            raise ValueError(f"{bank} training scalers differ from the run")


def _ordered_loader(bundle: Any, model_type: str, split: str) -> None:
    name = ({"validation": "session_val_loader", "test": "session_test_loader"}
            if model_type == "siamese_tcn" else
            {"validation": "validation_loader", "test": "test_loader"})[split]
    loader = getattr(bundle, name)
    if not isinstance(loader.sampler, SequentialSampler) or loader.drop_last:
        raise ValueError(f"{split} loader must retain all sessions in a stable order")


def _metrics(payload: dict[str, Any]) -> dict[str, float]:
    result = {key: float(payload[key]) for key in _METRICS}
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Non-finite aggregate metric")
    return result


def _policy_metric(labels: np.ndarray, predicted: np.ndarray, indices: np.ndarray, name: str) -> float:
    actual = labels[indices] == 1
    accepted = predicted[indices]
    tp = int(np.sum(actual & accepted))
    fp = int(np.sum(~actual & accepted))
    fn = int(np.sum(actual & ~accepted))
    if name == "far":
        return fp / int(np.sum(~actual))
    if name == "frr":
        return fn / int(np.sum(actual))
    if name == "accuracy":
        return float(np.mean(actual == accepted))
    return 2 * tp / max(2 * tp + fp + fn, 1)


def _paired_deltas(labels: np.ndarray, baseline: np.ndarray,
                   candidates: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    """Conditional paired-session intervals; models and thresholds stay fixed."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.size < 20 or not np.isin(labels, [0, 1]).all() or np.unique(labels).size != 2:
        return {"available": False, "reason": "requires at least 20 sessions and both classes"}
    if any(value.shape != labels.shape for value in (baseline, *candidates.values())):
        raise ValueError("Prediction and label counts do not match")
    result: dict[str, Any] = {"available": True, "comparisons": {}}
    for candidate, prediction in candidates.items():
        result["comparisons"][candidate] = {
            name: bootstrap_paired_interval(
                lambda indices: _policy_metric(labels, baseline, indices, name),
                lambda indices: _policy_metric(labels, prediction, indices, name),
                labels, replicates=500, random_seed=seed,
            ).to_dict()
            for name in ("accuracy", "f1", "far", "frr")
        }
    return result


def _paired_model_deltas(labels: np.ndarray, predictions: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    return _paired_deltas(labels, predictions["global"], {
        "blend_minus_global": predictions["blend"], "finetune_minus_global": predictions["finetune"],
    }, seed)


def evaluate_matched(
    run_root: str | Path, *, bank_a_target_user_id: str, bank_b_target_user_id: str,
    final_test: bool = False, blend_alpha: float = 0.7, finetune_epochs: int = 1,
    project_root: str | Path | None = None, anomaly_root: str | Path | None = None,
) -> dict[str, Any]:
    """Return only aggregate metrics. No thresholds or individual scores escape."""
    if not math.isfinite(blend_alpha) or not 0 <= blend_alpha <= 1 or finetune_epochs < 1:
        raise ValueError("blend_alpha must be in [0,1] and finetune_epochs must be positive")
    root = Path(run_root).resolve()
    summary = _read_json(root / "federated_run_summary.json")
    config = _check_run(summary, {"bank_a": bank_a_target_user_id, "bank_b": bank_b_target_user_id}, final_test)
    round_index = latest_round(root)
    entry = next(item for item in summary["rounds"] if item["round"] == round_index)
    if set(entry.get("banks", {})) != set(_BANKS):
        raise ValueError("Both banks must have completed the final round")
    seed = int(config["random_seed"])
    split_seed = config.get("split_seed")
    split_seed = seed if split_seed is None else int(split_seed)
    features, bilstm, siamese = MouseSequenceFeatureConfig(), MouseAuthenticationModelConfig(), SiameseTCNModelConfig()
    training = MouseAuthenticationTrainingConfig(
        epochs=int(config["local_epochs"]), learning_rate=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        early_stopping_patience=int(config["early_stopping_patience"]),
        early_stopping_min_delta=float(config["early_stopping_min_delta"]),
        heldout_validation_fraction=config.get("heldout_validation_fraction"),
        max_validation_far=config.get("max_validation_far"), random_seed=seed, split_seed=split_seed,
    )
    model_type = config["model_type"]
    model = initialize_global_model(model_type=model_type, feature_config=features,
                                    bilstm_config=bilstm, siamese_config=siamese)
    round_dir = root / f"round_{round_index}"
    global_weights = _load_weights(round_dir / "global" / "model.pt", round_index, model)
    project = Path(project_root).resolve() if project_root is not None else find_project_root(Path(__file__))
    if summary["initialization_type"] == "pretrained":
        configured = Path(config["pretrained_checkpoint"])
        configured = configured if configured.is_absolute() else project / configured
        if configured.resolve() != Path(summary["transfer_learning"]["path"]).resolve():
            raise ValueError("Pretrained checkpoint path does not match initialization metadata")
    output: dict[str, Any] = {
        "round": round_index, "model_type": model_type, "initialization_type": summary["initialization_type"],
        "global_checkpoint_sha256": _file_sha256(round_dir / "global" / "model.pt"),
        "random_seed": seed, "split_seed": split_seed,
        "identity_protocol": "heldout_sessions_seen_impostor_identities",
        "evaluation_split": "test" if final_test else "validation",
        "blend_alpha": blend_alpha, "finetune_epochs": finetune_epochs, "banks": {}, "paired_deltas": {},
    }
    source_checkpoint_sha256 = output["global_checkpoint_sha256"]
    if anomaly_root is not None:
        private_root = Path(anomaly_root).resolve()
        if private_root == root or root in private_root.parents:
            raise ValueError("Anomaly artifacts must be outside the source run")
        for bank in _BANKS:
            bank_dir = private_root / bank
            if bank_dir.resolve().parent != private_root:
                raise ValueError(f"Anomaly directory must remain bank-local for {bank}")
            for filename in ("independent_anomaly.pt", "global_model.pt", "blend_model.pt", "finetune_model.pt"):
                if (bank_dir / filename).exists():
                    raise FileExistsError(f"Bank-private artifact already exists: {bank_dir / filename}")
        output["policies"] = {}
    for bank, target in (("bank_a", bank_a_target_user_id), ("bank_b", bank_b_target_user_id)):
        bank_dir = round_dir / bank
        local_weights = _load_weights(bank_dir / "model.pt", round_index, model)
        original_calibration = _read_json(bank_dir / "thresholds.json")
        paths = resolve_bank_paths(bank_name=bank, project_root=project)
        if paths.bank_data_dir.name != bank or paths.events_path.parent != paths.bank_data_dir or not paths.events_path.is_file():
            raise ValueError(f"Missing or non-bank-local events for {bank}")
        client = FederatedBiometricClient(
            bank_name=bank, target_user_id=target, model_type=model_type, feature_config=features,
            bilstm_config=bilstm, siamese_config=siamese, training_config=training,
            project_root=project, fl_loss=config["fl_loss"],
        )
        if client.events_path != paths.events_path:
            raise ValueError(f"Unexpected client data path for {bank}")
        _seed_everything(seed + round_index + 100)
        tuned_bundle: list[Any] = []

        def train(weights: dict[str, torch.Tensor], epochs: int) -> dict[str, torch.Tensor]:
            with redirect_stdout(io.StringIO()):
                update, bundle = client.local_train(
                    weights, round_seed=seed + round_index + 100, local_epochs=epochs,
                    poison_labels=False, poison_rate=0.0, split_seed=split_seed,
                )
            tuned_bundle.append(bundle)
            return update.weights

        tuned = finetune_local_model(global_weights, train, finetune_epochs=finetune_epochs)
        bundle = tuned_bundle[0]
        _verify_bundle(bundle, original_calibration, bank=bank, round_index=round_index,
                       features=features, training=training)
        _ordered_loader(bundle, model_type, "validation")
        if final_test:
            _ordered_loader(bundle, model_type, "test")
        blend = personalize_model(global_weights, local_weights, blend_alpha)
        for key, tensor in global_weights.items():
            if not tensor.is_floating_point():
                blend[key] = tensor.clone()
        common = dict(round_index=round_index, bank_name=bank, model_type=model_type,
                      feature_config=features, bilstm_config=bilstm, siamese_config=siamese,
                      training_config=training, data_bundle=bundle)
        validation_bundle = replace(
            bundle, **({"session_test_loader": None} if model_type == "siamese_tcn" else {"test_loader": None})
        )
        validation_common = {**common, "data_bundle": validation_bundle}
        anomaly_scores = None
        if anomaly_root is not None:
            from app.agents.federated_learning.biometric.anomaly import fit_bank_anomaly, score_bank_anomaly
            anomaly_artifact_path = private_root / bank / "independent_anomaly.pt"
            with redirect_stdout(io.StringIO()):
                anomaly_model, anomaly_threshold = fit_bank_anomaly(
                    validation_bundle, output_path=anomaly_artifact_path,
                    random_seed=seed,
                )
                loader = (bundle.session_test_loader if final_test else bundle.session_val_loader) if (
                    model_type == "siamese_tcn") else (bundle.test_loader if final_test else bundle.validation_loader)
                anomaly_scores = np.asarray(score_bank_anomaly(anomaly_model, loader.dataset))
            dataset_labels = loader.dataset._labels.detach().cpu().numpy()
            if np.unique(dataset_labels).size != 2:
                raise ValueError(f"{bank} policy evaluation requires both classes")
            validation_loader = (
                bundle.session_val_loader if model_type == "siamese_tcn" else bundle.validation_loader
            )
            validation_counts = validation_loader.dataset._event_counts.detach().cpu().numpy()
            target_review_rate = config.get("quality_review_rate")
            if target_review_rate is None:
                target_review_rate = 0.10
            quality_info = fit_quality_event_count_cutoff(
                validation_counts, target_review_rate=float(target_review_rate)
            )
            cutoff = int(quality_info["event_count_cutoff"])
            anomaly_provenance = {
                "schema_version": 1,
                "bank": bank,
                "target_user_id": target,
                "round": round_index,
                "model_type": model_type,
                "condition": "independent_anomaly",
                "source_checkpoint_sha256": source_checkpoint_sha256,
                "threshold_artifact_sha256": _file_sha256(bank_dir / "thresholds.json"),
                "scaler_sha256": _scaler_sha256(bundle),
                "split": {
                    "calibration_split": "validation",
                    "split_seed": split_seed,
                    "validation_fraction": training.validation_fraction,
                    "heldout_validation_fraction": training.heldout_validation_fraction,
                },
            }
            private_anomaly = torch.load(
                anomaly_artifact_path, map_location="cpu", weights_only=True
            )
            if not isinstance(private_anomaly, dict) or not isinstance(
                private_anomaly.get("model_state_dict"), dict
            ) or not private_anomaly["model_state_dict"]:
                raise ValueError(f"Invalid bank-private anomaly artifact: {anomaly_artifact_path}")
            private_anomaly["provenance"] = {
                **anomaly_provenance,
                "model_state_sha256": _state_sha256(private_anomaly["model_state_dict"]),
            }
            private_anomaly["quality_cutoff"] = dict(quality_info)
            with anomaly_artifact_path.open("wb") as file:
                torch.save(private_anomaly, file)
            event_counts = loader.dataset._event_counts.detach().cpu().numpy()
            quality_scores = np.minimum(event_counts / cutoff, 1.0)
            policy_results: dict[str, Any] = {}
        results: dict[str, Any] = {}
        predictions: dict[str, np.ndarray] = {}
        labels_by_split: dict[str, np.ndarray] = {}
        for name, weights in (("global", global_weights), ("blend", blend), ("finetune", tuned)):
            with redirect_stdout(io.StringIO()):
                calibration = calibrate_bank_threshold(model_weights=weights, **validation_common)
                evaluated = (evaluate_model_split(split_name="test", model_weights=weights,
                             decision_threshold=calibration.threshold, **common)
                             if final_test else calibration.validation_artifacts)
            if anomaly_root is not None:
                model_path = private_root / bank / f"{name}_model.pt"
                calibration_payload = dict(calibration.payload)
                calibration_payload["quality_cutoff"] = dict(quality_info)
                calibration_payload["event_count_cutoff"] = cutoff
                provenance = {
                    "schema_version": 1,
                    "bank": bank,
                    "target_user_id": target,
                    "round": round_index,
                    "model_type": model_type,
                    "condition": name,
                    "source_checkpoint_sha256": source_checkpoint_sha256,
                    "threshold_artifact_sha256": _file_sha256(bank_dir / "thresholds.json"),
                    "scaler_sha256": _scaler_sha256(bundle),
                    "model_state_sha256": _state_sha256(weights),
                    "split": {
                        "calibration_split": "validation",
                        "split_seed": split_seed,
                        "validation_fraction": training.validation_fraction,
                        "heldout_validation_fraction": training.heldout_validation_fraction,
                    },
                }
                with model_path.open("xb") as file:
                    torch.save(
                        {
                            "model_state_dict": weights,
                            "round": round_index,
                            "model_type": model_type,
                            "condition": name,
                            "calibration": calibration_payload,
                            "quality_cutoff": dict(quality_info),
                            "provenance": provenance,
                        },
                        file,
                    )
            for split, labels in (("validation", calibration.validation_artifacts.labels), ("evaluation", evaluated.labels)):
                if split in labels_by_split and not np.array_equal(labels_by_split[split], labels):
                    raise ValueError(f"{bank} {split} session ordering differs between models")
                labels_by_split[split] = labels.copy()
            results[name] = _metrics(evaluated.metrics)
            probabilities = np.asarray(evaluated.probabilities)
            if probabilities.shape != evaluated.labels.shape or not np.isfinite(probabilities).all():
                raise ValueError(f"{bank} evaluation scores are invalid")
            predictions[name] = probabilities >= calibration.threshold
            if anomaly_scores is not None:
                if not np.array_equal(evaluated.labels, dataset_labels) or anomaly_scores.shape != probabilities.shape:
                    raise ValueError(f"{bank} anomaly and biometric session ordering differs")
                thresholds = PolicyThresholds(
                    similarity=calibration.threshold, anomaly=anomaly_threshold, quality=1.0
                )
                policies = {
                    variant: apply_policy(
                        probabilities, anomaly_scores, quality_scores,
                        thresholds=thresholds, variant=variant,
                    )
                    for variant in ("similarity_only", "independent_anomaly", "independent_three_signal")
                }
                indices = np.arange(len(dataset_labels))
                policy_results[name] = {
                    "quality_target_review_rate": float(target_review_rate),
                    "variants": {
                        variant: {
                            **{metric: _policy_metric(dataset_labels, policy.accepted, indices, metric)
                               for metric in ("accuracy", "f1", "far", "frr")},
                            "mfa_rate": policy.actions.count("trigger_mfa") / len(dataset_labels),
                            "review_rate": policy.actions.count("manual_review") / len(dataset_labels),
                            "coverage": 1.0 - policy.actions.count("manual_review") / len(dataset_labels),
                        }
                        for variant, policy in policies.items()
                    },
                    "paired_delta_vs_similarity_only": _paired_deltas(
                        dataset_labels,
                        policies["similarity_only"].accepted,
                        {name: policy.accepted for name, policy in policies.items()
                         if name != "similarity_only"},
                        seed,
                    ),
                }
        output["banks"][bank] = results
        output["paired_deltas"][bank] = _paired_model_deltas(labels_by_split["evaluation"], predictions, seed)
        if anomaly_scores is not None:
            output["policies"][bank] = policy_results
    return output


def main(argv: list[str] | None = None) -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--bank-a-target-user-id", required=True)
    parser.add_argument("--bank-b-target-user-id", required=True)
    parser.add_argument("--output", required=True, help="Public aggregate JSON output path")
    parser.add_argument("--final-test", action="store_true", help="Explicitly evaluate held-out test sessions")
    parser.add_argument("--blend-alpha", type=float, default=0.7, help="Global-model weight in blend")
    parser.add_argument("--finetune-epochs", type=int, default=1)
    parser.add_argument("--anomaly-root", help="Optional bank-private root for independent anomaly artifacts")
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    run_root = Path(args.run_root).resolve()
    if output == run_root or run_root in output.parents or output.exists():
        raise ValueError("Output must be a new file outside the source run")
    if args.anomaly_root:
        private_root = Path(args.anomaly_root).resolve()
        if output == private_root or private_root in output.parents:
            raise ValueError("Public output must be outside the bank-private anomaly root")
    result = evaluate_matched(
        args.run_root, bank_a_target_user_id=args.bank_a_target_user_id,
        bank_b_target_user_id=args.bank_b_target_user_id, final_test=args.final_test,
        blend_alpha=args.blend_alpha, finetune_epochs=args.finetune_epochs,
        anomaly_root=args.anomaly_root,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
