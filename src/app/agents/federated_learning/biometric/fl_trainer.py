from __future__ import annotations

from argparse import ArgumentParser, Namespace
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd
import torch

from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationModelConfig,
    MouseAuthenticationTrainingConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.paths import find_project_root, resolve_bank_paths
from app.agents.federated_learning.biometric.evaluation import (
    calibrate_bank_threshold,
    evaluate_model_split,
    save_bank_evaluation_artifacts,
)
from app.agents.federated_learning.biometric.fedavg_server import FedAvgServer, FedAvgServerConfig
from app.agents.federated_learning.biometric.fl_client import ClientUpdate, FederatedBiometricClient
from app.agents.federated_learning.biometric.personalization import (
    PersonalizationConfig,
    finetune_local_model,
    personalize_model,
)
from app.agents.federated_learning.biometric.security import (
    SecurityConfig,
    clip_updates,
    detect_anomalous_update,
    reject_client_update,
)


@dataclass(frozen=True)
class FederatedRunConfig:
    rounds: int = 3
    local_epochs: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 1e-3
    model_type: str = "siamese_tcn"
    random_seed: int = 42
    split_seed: int | None = None
    debug: bool = False
    output_root: str = "outputs/federated_learning"
    pretrained_checkpoint: str | None = None
    fedavg_temperature: float = 0.7
    enable_secure_aggregation: bool = True
    secure_mode: str = "clip_noise"
    secure_max_norm: float = 10.0
    secure_sigma: float = 1e-3
    enable_security_defense: bool = False
    max_update_norm: float = 250.0
    max_deviation_norm: float = 250.0
    clip_update_norm: float = 100.0
    poisoning_enabled: bool = False
    poisoning_bank: str = "bank_b"
    poisoning_rate: float = 0.0
    personalization_mode: str = "blend"  # blend | finetune | none
    personalization_alpha: float = 0.7
    personalization_finetune_epochs: int = 1
    enable_personalization: bool = False
    personalization_epochs: int = 1
    fl_loss: str = "focal"
    heldout_validation_fraction: float | None = None
    max_validation_far: float | None = None
    quality_review_rate: float | None = None
    evaluate_test_each_round: bool = True
    bank_a_target_user_id: str | None = None
    bank_b_target_user_id: str | None = None


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _default_target_user_id(project_root: Path, bank_name: str) -> str:
    events_path = resolve_bank_paths(bank_name=bank_name, project_root=project_root).events_path
    events = pd.read_csv(events_path)
    users = sorted(events["user_id"].astype(str).unique().tolist())
    if not users:
        raise ValueError(f"No users found for {bank_name} in {events_path}")
    return users[0]


def _resolve_pretrained_checkpoint(project_root: Path, config: FederatedRunConfig) -> Path | None:
    if not config.pretrained_checkpoint:
        return None
    checkpoint = Path(config.pretrained_checkpoint)
    resolved = checkpoint if checkpoint.is_absolute() else project_root / checkpoint
    if not resolved.exists():
        raise FileNotFoundError(f"Pretrained biometric checkpoint not found: {resolved}")
    return resolved


def _assert_no_user_overlap(project_root: Path) -> None:
    bank_a_events = pd.read_csv(resolve_bank_paths(bank_name="bank_a", project_root=project_root).events_path)
    bank_b_events = pd.read_csv(resolve_bank_paths(bank_name="bank_b", project_root=project_root).events_path)
    users_a = set(bank_a_events["user_id"].astype(str).unique().tolist())
    users_b = set(bank_b_events["user_id"].astype(str).unique().tolist())
    overlap = sorted(users_a.intersection(users_b))
    if overlap:
        raise ValueError(f"User overlap detected across banks: {overlap[:10]}")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _should_stop_early(
    history: list[dict[str, Any]],
    *,
    patience: int = 2,
    min_delta: float = 0.05,
    min_validation_f1: float = 0.5,
    min_validation_roc_auc: float = 0.7,
) -> bool:
    if len(history) < patience + 1:
        return False

    recent = history[-(patience + 1) :]
    best_validation_f1 = max(
        max(_safe_float(bank.get("validation", {}).get("f1", 0.0)) for bank in item.get("banks", {}).values())
        for item in recent
    )
    best_validation_roc_auc = max(
        max(_safe_float(bank.get("validation", {}).get("roc_auc", 0.0)) for bank in item.get("banks", {}).values())
        for item in recent
    )
    if best_validation_f1 < min_validation_f1 or best_validation_roc_auc < min_validation_roc_auc:
        return True

    last_global_f1 = _safe_float(recent[-1].get("global", {}).get("weighted_f1", 0.0))
    prior_global_f1 = _safe_float(recent[-2].get("global", {}).get("weighted_f1", 0.0))
    if last_global_f1 < prior_global_f1 - min_delta:
        return True

    return False


def _save_bank_round_outputs(
    *,
    output_root: Path,
    round_index: int,
    update: ClientUpdate,
    metrics: dict[str, Any],
    threshold_payload: dict[str, Any],
    diagnostics_payload: dict[str, Any],
    personalized_weights: dict[str, torch.Tensor] | None,
) -> None:
    bank_dir = output_root / f"round_{round_index}" / update.bank_name
    bank_dir.mkdir(parents=True, exist_ok=True)

    model_path = bank_dir / "model.pt"
    metrics_path = bank_dir / "metrics.json"
    thresholds_path = bank_dir / "thresholds.json"
    threshold_path = bank_dir / "threshold.json"
    diagnostics_path = bank_dir / "diagnostics.json"

    torch.save({"model_state_dict": update.local_model_weights or update.weights, "round": round_index}, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    thresholds_path.write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")
    threshold_path.write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")
    diagnostics_path.write_text(json.dumps(diagnostics_payload, indent=2), encoding="utf-8")

    if personalized_weights is not None:
        torch.save(
            {"model_state_dict": personalized_weights, "round": round_index, "type": "personalized"},
            bank_dir / "personalized_model.pt",
        )


def run_federated_training(config: FederatedRunConfig) -> dict[str, Any]:
    if config.rounds < 1:
        raise ValueError("rounds must be positive")
    if config.local_epochs < 1:
        raise ValueError("local_epochs must be positive")
    if config.learning_rate <= 0.0:
        raise ValueError("learning_rate must be positive")
    if config.weight_decay < 0.0:
        raise ValueError("weight_decay must be non-negative")
    if config.split_seed is not None and config.split_seed < 0:
        raise ValueError("split_seed must be non-negative")
    if config.early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be positive")
    if config.heldout_validation_fraction is not None and not (
        0.0 < config.heldout_validation_fraction < 1.0
    ):
        raise ValueError("heldout_validation_fraction must be between 0 and 1")
    if config.max_validation_far is not None and not 0.0 <= config.max_validation_far <= 1.0:
        raise ValueError("max_validation_far must be between 0 and 1")
    if config.quality_review_rate is not None:
        if not 0.0 < config.quality_review_rate < 1.0:
            raise ValueError("quality_review_rate must be between 0 and 1")
        if config.heldout_validation_fraction is None:
            raise ValueError("quality_review_rate requires heldout_validation_fraction")

    project_root = find_project_root(Path(__file__))
    _seed_everything(config.random_seed)
    _assert_no_user_overlap(project_root)

    output_root = (project_root / config.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    pretrained_checkpoint = _resolve_pretrained_checkpoint(project_root, config)

    feature_config = MouseSequenceFeatureConfig()
    bilstm_config = MouseAuthenticationModelConfig()
    siamese_config = SiameseTCNModelConfig()
    training_config = MouseAuthenticationTrainingConfig(
        epochs=config.local_epochs,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        early_stopping_patience=config.early_stopping_patience,
        early_stopping_min_delta=config.early_stopping_min_delta,
        random_seed=config.random_seed,
        split_seed=config.split_seed,
        heldout_validation_fraction=config.heldout_validation_fraction,
        max_validation_far=config.max_validation_far,
    )

    server = FedAvgServer(
        config=FedAvgServerConfig(
            model_type=config.model_type,
            output_root=str(output_root),
            pretrained_checkpoint=str(pretrained_checkpoint) if pretrained_checkpoint else None,
            secure_mode=config.secure_mode,
            secure_max_norm=config.secure_max_norm,
            secure_sigma=config.secure_sigma,
            secure_seed=config.random_seed,
            fedavg_temperature=config.fedavg_temperature,
        ),
        feature_config=feature_config,
        bilstm_config=bilstm_config,
        siamese_config=siamese_config,
    )

    bank_a_user = config.bank_a_target_user_id or _default_target_user_id(project_root, "bank_a")
    bank_b_user = config.bank_b_target_user_id or _default_target_user_id(project_root, "bank_b")

    clients = {
        "bank_a": FederatedBiometricClient(
            bank_name="bank_a",
            target_user_id=bank_a_user,
            model_type=config.model_type,
            feature_config=feature_config,
            bilstm_config=bilstm_config,
            siamese_config=siamese_config,
            training_config=training_config,
            project_root=project_root,
            fl_loss=config.fl_loss,
        ),
        "bank_b": FederatedBiometricClient(
            bank_name="bank_b",
            target_user_id=bank_b_user,
            model_type=config.model_type,
            feature_config=feature_config,
            bilstm_config=bilstm_config,
            siamese_config=siamese_config,
            training_config=training_config,
            project_root=project_root,
            fl_loss=config.fl_loss,
        ),
    }

    security_config = SecurityConfig(
        enabled=config.enable_security_defense,
        max_update_norm=config.max_update_norm,
        max_deviation_norm=config.max_deviation_norm,
        clip_norm=config.clip_update_norm,
        poisoning_enabled=config.poisoning_enabled,
        poisoning_bank=config.poisoning_bank,
        poisoning_rate=config.poisoning_rate,
        seed=config.random_seed,
    )

    personalization_config = PersonalizationConfig(
        mode=config.personalization_mode,
        alpha=config.personalization_alpha,
        finetune_epochs=config.personalization_finetune_epochs,
    )

    run_history: list[dict[str, Any]] = []
    stopped_early = False

    for round_index in range(1, config.rounds + 1):
        global_weights = server.broadcast_global_model()

        accepted_updates: list[ClientUpdate] = []
        client_weights: list[dict[str, torch.Tensor]] = []
        client_sizes: list[int] = []
        client_bundles: dict[str, Any] = {}
        security_events: list[dict[str, Any]] = []

        for bank_name, client in clients.items():
            poisoning_active = (
                security_config.poisoning_enabled
                and security_config.poisoning_rate > 0.0
                and bank_name == security_config.poisoning_bank
            )
            update, bundle = client.local_train(
                global_weights,
                round_seed=config.random_seed + round_index,
                local_epochs=config.local_epochs,
                poison_labels=poisoning_active,
                poison_rate=security_config.poisoning_rate,
                split_seed=config.random_seed if config.split_seed is None else config.split_seed,
            )
            client_bundles[bank_name] = bundle

            if security_config.enabled:
                report = detect_anomalous_update(
                    global_weights,
                    update.weights,
                    max_update_norm=security_config.max_update_norm,
                    max_deviation_norm=security_config.max_deviation_norm,
                )
                report["bank_name"] = bank_name
                if reject_client_update(report):
                    security_events.append({**report, "rejected": True})
                    continue
                clipped_update = clip_updates(
                    client.compute_weight_update(global_weights, update.weights),
                    max_norm=security_config.clip_norm,
                )
                update.weights = {
                    key: global_weights[key].detach() + clipped_update[key].detach()
                    for key in global_weights
                }
                security_events.append({**report, "rejected": False})

            accepted_updates.append(update)
            client_weights.append(update.weights)
            client_sizes.append(update.sample_count)

        if not accepted_updates:
            raise RuntimeError("All client updates were rejected; cannot continue federated rounds")

        secure_diag: dict[str, Any] = {"mode": "none"}
        if config.enable_secure_aggregation:
            aggregated_weights, secure_diag = server.aggregate_secure(client_weights, client_sizes)
        else:
            aggregated_weights = server.aggregate_weights(client_weights, client_sizes)

        aggregated_weights = server.apply_temperature(global_weights, aggregated_weights)

        # Preflight the candidate model before committing it. If evaluation
        # detects numerical instability, preserve the last valid global model
        # and continue the remaining rounds instead of aborting the run.
        threshold_cache: dict[str, Any] = {}
        fallback_reason: str | None = None
        for update in accepted_updates:
            try:
                threshold_cache[update.bank_name] = calibrate_bank_threshold(
                    round_index=round_index,
                    bank_name=update.bank_name,
                    model_type=config.model_type,
                    model_weights=aggregated_weights,
                    feature_config=feature_config,
                    bilstm_config=bilstm_config,
                    siamese_config=siamese_config,
                    training_config=training_config,
                    data_bundle=client_bundles[update.bank_name],
                    quality_review_rate=config.quality_review_rate,
                )
            except FloatingPointError as exc:
                fallback_reason = str(exc)
                break

        if fallback_reason is not None:
            aggregated_weights = {key: value.detach().clone() for key, value in global_weights.items()}
            threshold_cache = {}
            for update in accepted_updates:
                threshold_cache[update.bank_name] = calibrate_bank_threshold(
                    round_index=round_index,
                    bank_name=update.bank_name,
                    model_type=config.model_type,
                    model_weights=aggregated_weights,
                    feature_config=feature_config,
                    bilstm_config=bilstm_config,
                    siamese_config=siamese_config,
                    training_config=training_config,
                    data_bundle=client_bundles[update.bank_name],
                    quality_review_rate=config.quality_review_rate,
                )
            security_events.append(
                {
                    "type": "global_model_fallback",
                    "round": round_index,
                    "reason": fallback_reason,
                    "rejected_candidate": True,
                }
            )

        server.load_global_weights(aggregated_weights)

        round_metrics: dict[str, Any] = {"round": round_index, "banks": {}, "global": {}}

        personalized_models: dict[str, dict[str, torch.Tensor] | None] = {}

        for update in accepted_updates:
            bundle = client_bundles[update.bank_name]
            threshold_artifacts = threshold_cache[update.bank_name]
            decision_threshold = float(threshold_artifacts.threshold)
            split_evaluations = {
                "train": evaluate_model_split(
                    round_index=round_index,
                    bank_name=update.bank_name,
                    split_name="train",
                    model_type=config.model_type,
                    model_weights=aggregated_weights,
                    feature_config=feature_config,
                    bilstm_config=bilstm_config,
                    siamese_config=siamese_config,
                    training_config=training_config,
                    data_bundle=bundle,
                    decision_threshold=decision_threshold,
                ),
                "validation": threshold_artifacts.validation_artifacts,
            }
            if config.evaluate_test_each_round:
                split_evaluations["test"] = evaluate_model_split(
                    round_index=round_index,
                    bank_name=update.bank_name,
                    split_name="test",
                    model_type=config.model_type,
                    model_weights=aggregated_weights,
                    feature_config=feature_config,
                    bilstm_config=bilstm_config,
                    siamese_config=siamese_config,
                    training_config=training_config,
                    data_bundle=bundle,
                    decision_threshold=decision_threshold,
                )
            personalized_weights: dict[str, torch.Tensor] | None = None
            if config.enable_personalization:
                personalized_weights = clients[update.bank_name].personalize_head_only(
                    aggregated_weights,
                    round_seed=config.random_seed + round_index + 500,
                    local_epochs=config.personalization_epochs,
                )
            elif personalization_config.mode == "blend":
                personalized_weights = personalize_model(
                    aggregated_weights,
                    update.local_model_weights or update.weights,
                    personalization_config.alpha,
                )
            elif personalization_config.mode == "finetune":
                client = clients[update.bank_name]

                def _train_fn(weights: dict[str, torch.Tensor], epochs: int) -> dict[str, torch.Tensor]:
                    tuned_update, _ = client.local_train(
                        weights,
                        round_seed=config.random_seed + round_index + 100,
                        local_epochs=epochs,
                        poison_labels=False,
                        poison_rate=0.0,
                        split_seed=config.random_seed if config.split_seed is None else config.split_seed,
                    )
                    return tuned_update.weights

                personalized_weights = finetune_local_model(
                    aggregated_weights,
                    _train_fn,
                    finetune_epochs=personalization_config.finetune_epochs,
                )

            round_metrics["banks"][update.bank_name] = {
                "train_global_model": split_evaluations["train"].metrics,
                "validation": split_evaluations["validation"].metrics,
                "training_diagnostics": update.training_diagnostics,
                "sample_count": update.sample_count,
            }
            if config.evaluate_test_each_round:
                round_metrics["banks"][update.bank_name]["test_global_model"] = (
                    split_evaluations["test"].metrics
                )

            bank_dir = output_root / f"round_{round_index}" / update.bank_name
            if config.evaluate_test_each_round:
                save_bank_evaluation_artifacts(
                    output_dir=bank_dir,
                    evaluation=split_evaluations["test"],
                )

            _save_bank_round_outputs(
                output_root=output_root,
                round_index=round_index,
                update=update,
                metrics=round_metrics["banks"][update.bank_name],
                threshold_payload=threshold_artifacts.payload,
                diagnostics_payload={
                    "round": round_index,
                    "bank": update.bank_name,
                    "threshold": threshold_artifacts.payload,
                    "splits": {
                        split_name: artifacts.diagnostics
                        for split_name, artifacts in split_evaluations.items()
                    },
                },
                personalized_weights=personalized_weights,
            )
            personalized_models[update.bank_name] = personalized_weights

        # Round stopping uses validation metrics; test data is reserved for final evaluation.
        total_samples = float(sum(update.sample_count for update in accepted_updates))
        weighted_acc = 0.0
        weighted_f1 = 0.0
        for update in accepted_updates:
            bank_payload = round_metrics["banks"][update.bank_name]["validation"]
            ratio = float(update.sample_count) / total_samples
            weighted_acc += ratio * float(bank_payload["accuracy"])
            weighted_f1 += ratio * float(bank_payload["f1"])

        round_metrics["global"] = {
            "weighted_accuracy": float(weighted_acc),
            "weighted_f1": float(weighted_f1),
            "metric_source": "validation",
            "accepted_clients": [update.bank_name for update in accepted_updates],
            "secure_aggregation": secure_diag,
            "security_events": security_events,
            "fedavg_temperature": config.fedavg_temperature,
        }

        server.save_global_checkpoint(
            round_index=round_index,
            metrics=round_metrics,
        )

        run_history.append(round_metrics)

        if round_index < config.rounds and _should_stop_early(
            run_history,
            patience=2,
            min_delta=0.05,
            min_validation_f1=0.5,
            min_validation_roc_auc=0.7,
        ):
            stopped_early = True
            print(
                "[early_stop] Validation metrics have collapsed across consecutive rounds; "
                f"stopping federated training at round {round_index}."
            )
            break

        if config.debug:
            print(
                f"[round={round_index}] weighted_accuracy={weighted_acc:.4f} "
                f"weighted_f1={weighted_f1:.4f} accepted_clients={len(accepted_updates)}"
            )

    summary = {
        "config": asdict(config),
        "transfer_learning": server.transfer_metadata,
        "initialization_type": server.transfer_metadata.get("initialization_type", "unknown"),
        "stopped_early": stopped_early,
        "rounds": run_history,
    }
    summary_path = output_root / "federated_run_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _parse_args(argv: list[str] | None) -> Namespace:
    parser = ArgumentParser(description="Run biometric cross-silo federated training (bank_a, bank_b)")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--early-stopping-min-delta", type=float, default=1e-3)
    parser.add_argument("--model-type", choices=["bilstm_cnn", "siamese_tcn"], default="siamese_tcn")
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=None)
    parser.add_argument("--output-root", default="outputs/federated_learning")
    parser.add_argument("--pretrained-checkpoint", default=None)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--fedavg-temperature", type=float, default=0.7)

    parser.add_argument("--disable-secure-aggregation", action="store_true")
    parser.add_argument(
        "--secure-mode",
        choices=["clip_noise", "update_clip_noise", "noise_only", "none"],
        default="clip_noise",
    )
    parser.add_argument("--secure-max-norm", type=float, default=10.0)
    parser.add_argument("--secure-sigma", type=float, default=1e-3)

    parser.add_argument("--enable-security-defense", action="store_true")
    parser.add_argument("--max-update-norm", type=float, default=250.0)
    parser.add_argument("--max-deviation-norm", type=float, default=250.0)
    parser.add_argument("--clip-update-norm", type=float, default=100.0)

    parser.add_argument("--enable-poisoning", action="store_true")
    parser.add_argument("--poisoning-bank", choices=["bank_a", "bank_b"], default="bank_b")
    parser.add_argument("--poisoning-rate", type=float, default=0.0)

    parser.add_argument("--personalization-mode", choices=["blend", "finetune", "none"], default="blend")
    parser.add_argument("--personalization-alpha", type=float, default=0.7)
    parser.add_argument("--personalization-finetune-epochs", type=int, default=1)
    parser.add_argument("--enable-personalization", action="store_true")
    parser.add_argument("--personalization-epochs", type=int, default=1)
    parser.add_argument("--fl-loss", choices=["weighted_bce", "focal"], default="focal")
    parser.add_argument("--heldout-validation-fraction", type=float, default=None)
    parser.add_argument("--max-validation-far", type=float, default=None)
    parser.add_argument("--quality-review-rate", type=float, default=None)
    parser.add_argument(
        "--skip-test-evaluation",
        action="store_true",
        help="Do not evaluate held-out test sessions during training/model selection",
    )

    parser.add_argument("--bank-a-target-user-id", default=None)
    parser.add_argument("--bank-b-target-user-id", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = FederatedRunConfig(
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        model_type=args.model_type,
        random_seed=args.random_seed,
        split_seed=args.split_seed,
        debug=args.debug,
        output_root=args.output_root,
        pretrained_checkpoint=args.pretrained_checkpoint,
        fedavg_temperature=args.fedavg_temperature,
        enable_secure_aggregation=not args.disable_secure_aggregation,
        secure_mode=args.secure_mode,
        secure_max_norm=args.secure_max_norm,
        secure_sigma=args.secure_sigma,
        enable_security_defense=args.enable_security_defense,
        max_update_norm=args.max_update_norm,
        max_deviation_norm=args.max_deviation_norm,
        clip_update_norm=args.clip_update_norm,
        poisoning_enabled=args.enable_poisoning,
        poisoning_bank=args.poisoning_bank,
        poisoning_rate=args.poisoning_rate,
        personalization_mode=args.personalization_mode,
        personalization_alpha=args.personalization_alpha,
        personalization_finetune_epochs=args.personalization_finetune_epochs,
        enable_personalization=args.enable_personalization,
        personalization_epochs=args.personalization_epochs,
        fl_loss=args.fl_loss,
        heldout_validation_fraction=args.heldout_validation_fraction,
        max_validation_far=args.max_validation_far,
        quality_review_rate=args.quality_review_rate,
        evaluate_test_each_round=not args.skip_test_evaluation,
        bank_a_target_user_id=args.bank_a_target_user_id,
        bank_b_target_user_id=args.bank_b_target_user_id,
    )
    result = run_federated_training(config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
