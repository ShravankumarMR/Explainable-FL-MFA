from __future__ import annotations

from argparse import ArgumentParser, Namespace
from contextlib import suppress
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from typing import Sequence

import mlflow
import torch

from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationTrainingConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.data import load_mouse_events_frame
from app.agents.biometric.mouse_authentication.local_client import SiameseLocalClient
from app.agents.biometric.mouse_authentication.metrics import (
    compute_operating_point_metrics,
    compute_roc_det_curve,
)
from app.agents.biometric.mouse_authentication.paths import resolve_bank_paths
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import (
    SiameseTCNTrainer,
    create_siamese_dataloaders,
)
from app.core.settings import Settings, get_settings


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdout_encoding()
    args = _parse_args(argv)
    project_root = _find_project_root()
    bank_paths = resolve_bank_paths(
        bank_name=args.bank,
        project_root=project_root,
    )
    events_path = bank_paths.events_path
    if args.events_path is not None:
        events_path = (
            (project_root / args.events_path).resolve()
            if not Path(args.events_path).is_absolute()
            else Path(args.events_path)
        )
    settings = get_settings()
    resolved_device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if args.all_users and args.target_user_id:
        raise ValueError("Do not pass --target-user-id when --all-users is enabled")
    if not args.all_users and not args.target_user_id:
        raise ValueError("--target-user-id is required unless --all-users is enabled")
    if args.federated_mode and args.all_users:
        raise ValueError("--federated-mode supports a single target user per invocation")

    feature_config = MouseSequenceFeatureConfig(
        max_sequence_length=args.max_sequence_length,
        min_sequence_length=args.min_sequence_length,
    )
    model_config = SiameseTCNModelConfig(
        tcn_channels=tuple(args.tcn_channels),
        kernel_size=args.tcn_kernel_size,
        embed_dim=args.tcn_embed_dim,
        dropout=args.dropout,
        contrastive_margin=args.contrastive_margin,
    )
    training_config = MouseAuthenticationTrainingConfig(
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        validation_fraction=args.validation_fraction,
        heldout_validation_fraction=args.heldout_validation_fraction,
        random_seed=args.random_seed,
        decision_threshold=args.decision_threshold,
        device=resolved_device,
        max_validation_far=args.max_validation_far,
        split_seed=args.split_seed,
    )
    torch.manual_seed(args.random_seed)

    print(f"Loading events from: {events_path}")
    print("Model type        : siamese_tcn")
    print(f"Bank              : {bank_paths.bank_name}")
    if training_config.heldout_validation_fraction is not None:
        print(
            "Held-out validation enabled: impostor identities may overlap with training; "
            "validation and test impostor identities are disjoint."
        )

    if args.all_users:
        target_users = _list_available_users(events_path, bank_name=bank_paths.bank_name)
        print(f"Training across all users: count={len(target_users)}")
    else:
        _validate_target_user(events_path, args.target_user_id, bank_name=bank_paths.bank_name)
        target_users = [args.target_user_id]

    for target_user_id in target_users:
        output_path, metrics_path = _build_output_paths(
            project_root,
            args,
            bank_paths=bank_paths,
            target_user_id=target_user_id,
        )
        _train_single_user(
            args=args,
            settings=settings,
            bank_name=bank_paths.bank_name,
            events_path=events_path,
            output_path=output_path,
            metrics_path=metrics_path,
            target_user_id=target_user_id,
            feature_config=feature_config,
            siamese_config=model_config,
            training_config=training_config,
            resolved_device=resolved_device,
            federated_mode=args.federated_mode,
        )

    return 0


def _configure_stdout_encoding() -> None:
    stdout = getattr(sys, "stdout", None)
    if stdout is not None and hasattr(stdout, "reconfigure"):
        stdout.reconfigure(encoding="utf-8", errors="replace")


def _parse_args(argv: Sequence[str] | None) -> Namespace:
    parser = ArgumentParser(description="Train a Siamese TCN mouse authentication model for one user.")
    parser.add_argument("--target-user-id", required=False, help="Legitimate user identifier.")
    parser.add_argument("--all-users", action="store_true", help="Train one model per available user.")
    parser.add_argument(
        "--bank",
        choices=["global", "bank_a", "bank_b"],
        default="global",
        help="Bank partition to train on.",
    )
    parser.add_argument(
        "--events-path",
        default=None,
        help="Optional path override for processed mouse events dataset.",
    )
    parser.add_argument(
        "--output-path",
        default=None,
        help="Path to save checkpoint. Defaults to artifacts/mouse_authentication/siamese_tcn/<user>.pt.",
    )
    parser.add_argument("--max-sequence-length", type=int, default=256)
    parser.add_argument("--min-sequence-length", type=int, default=8)
    parser.add_argument(
        "--tcn-channels",
        nargs="+",
        type=int,
        default=[64, 128, 128],
        help="TCN encoder channel widths (one per residual block; dilation doubles each block).",
    )
    parser.add_argument("--tcn-embed-dim", type=int, default=64,
                        help="Dimensionality of the Siamese session embedding.")
    parser.add_argument("--tcn-kernel-size", type=int, default=3,
                        help="Conv kernel size used in every TCN residual block.")
    parser.add_argument("--contrastive-margin", type=float, default=0.2,
                        help="Margin for CosineEmbeddingLoss.")
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument(
        "--heldout-validation-fraction",
        type=float,
        default=None,
        help=(
            "Split source-test sessions for validation and final test; impostor identities "
            "may overlap training but are disjoint between validation and test."
        ),
    )
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Fix the data split separately from --random-seed; defaults to the random seed.",
    )
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument(
        "--max-validation-far",
        type=float,
        default=None,
        help="Optional maximum validation false-accept rate (0 to 1); default maximizes F1.",
    )
    parser.add_argument("--device", default=None, help="Torch device override, for example cpu/cuda.")
    parser.add_argument("--disable-mlflow", action="store_true", help="Disable MLflow tracking.")
    parser.add_argument(
        "--skip-test-evaluation",
        action="store_true",
        help="Save a validation-only run without scoring the final test split.",
    )
    parser.add_argument(
        "--federated-mode",
        action="store_true",
        help="Run local training in FL mode and return model weights payload without checkpoint writes.",
    )
    parser.add_argument("--mlflow-tracking-uri", default=None, help="Override MLflow tracking URI.")
    parser.add_argument(
        "--mlflow-experiment-name",
        default="mouse_authentication",
        help="MLflow experiment name used when tracking is enabled.",
    )
    parser.add_argument("--mlflow-run-name", default=None, help="Optional MLflow run name.")
    parser.add_argument(
        "--include-test-split",
        action="store_true",
        help="Deprecated and ignored. Test sessions are never included in training.",
    )
    args = parser.parse_args(argv)
    if args.include_test_split:
        raise ValueError("--include-test-split is disabled to prevent leakage from test into training")
    if args.max_validation_far is not None and not 0.0 <= args.max_validation_far <= 1.0:
        parser.error("--max-validation-far must be between 0 and 1")
    return args


def _find_project_root() -> Path:
    current = Path(__file__).resolve()
    for candidate in (current, *current.parents):
        if (candidate / "pyproject.toml").exists():
            return candidate
    raise FileNotFoundError("Unable to locate project root containing pyproject.toml")


def _build_output_paths(
    project_root: Path,
    args: Namespace,
    *,
    bank_paths: object,
    target_user_id: str,
) -> tuple[Path, Path]:
    if args.output_path:
        if args.all_users:
            if "{user_id}" in args.output_path:
                output_path = Path(args.output_path.replace("{user_id}", target_user_id))
            else:
                base_path = Path(args.output_path)
                if base_path.suffix:
                    raise ValueError(
                        "When --all-users is enabled, --output-path must be a directory or contain {user_id}"
                    )
                output_path = base_path / f"{target_user_id}.pt"
        else:
            output_path = Path(args.output_path)
        resolved_output = (
            output_path.resolve()
            if output_path.is_absolute()
            else (project_root / output_path).resolve()
        )
        resolved_metrics = resolved_output.with_name(f"{resolved_output.stem}_metrics.json")
        return resolved_output, resolved_metrics
    if bank_paths.bank_name == "global":
        output = (
            project_root
            / "artifacts"
            / "mouse_authentication"
            / "siamese_tcn"
            / f"{target_user_id}.pt"
        ).resolve()
        metrics = output.with_name(f"{output.stem}_metrics.json")
        return output, metrics

    output = (bank_paths.checkpoints_dir / "siamese_tcn" / f"{target_user_id}.pt").resolve()
    metrics = (bank_paths.metrics_dir / "siamese_tcn" / f"{target_user_id}_metrics.json").resolve()
    return output, metrics


def _validate_target_user(
    events_path: Path,
    target_user_id: str,
    bank_name: str = "global",
) -> None:
    events = load_mouse_events_frame(events_path)
    events = events[events["split"].astype(str).str.lower() == "training"].copy()
    if bank_name != "global" and "bank_name" in events.columns:
        events = events[events["bank_name"].astype(str).str.lower() == bank_name].copy()
    available_users = set(events["user_id"].astype(str).unique().tolist())
    if target_user_id not in available_users:
        sample_users = ", ".join(sorted(available_users)[:10])
        raise ValueError(
            f"target_user_id '{target_user_id}' not found in dataset. Available users include: {sample_users}"
        )


def _list_available_users(
    events_path: Path,
    bank_name: str = "global",
) -> list[str]:
    events = load_mouse_events_frame(events_path)
    events = events[events["split"].astype(str).str.lower() == "training"].copy()
    if bank_name != "global" and "bank_name" in events.columns:
        events = events[events["bank_name"].astype(str).str.lower() == bank_name].copy()
    users = sorted(events["user_id"].astype(str).unique().tolist())
    if not users:
        raise ValueError("No users found in the dataset for the selected split filter")
    return users


def _train_single_user(
    *,
    args: Namespace,
    settings: Settings,
    bank_name: str,
    events_path: Path,
    output_path: Path,
    metrics_path: Path,
    target_user_id: str,
    feature_config: MouseSequenceFeatureConfig,
    siamese_config: SiameseTCNModelConfig,
    training_config: MouseAuthenticationTrainingConfig,
    resolved_device: str,
    federated_mode: bool = False,
) -> dict[str, object] | None:
    bundle = create_siamese_dataloaders(
        events_source=events_path,
        target_user_id=target_user_id,
        feature_config=feature_config,
        bank_name=bank_name,
        batch_size=training_config.batch_size,
        validation_fraction=training_config.validation_fraction,
        heldout_validation_fraction=training_config.heldout_validation_fraction,
        random_seed=training_config.random_seed,
        split_seed=training_config.split_seed,
    )

    input_dim = len(feature_config.timing_features) + len(feature_config.movement_features)
    model = SiameseTCNModel(input_dim=input_dim, config=siamese_config)
    trainer = SiameseTCNTrainer(model=model, config=training_config)

    print(
        "Training siamese_tcn mouse authentication model "
        f"for user={target_user_id} train_sessions={bundle.train_size} "
        f"validation_sessions={bundle.validation_size} "
        f"test_sessions={bundle.test_size} device={resolved_device}"
    )

    mlflow_tracking_enabled = not args.disable_mlflow
    if mlflow_tracking_enabled:
        tracking_uri = args.mlflow_tracking_uri or settings.mlflow_tracking_uri
        try:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_experiment(args.mlflow_experiment_name)
            mlflow.start_run(run_name=args.mlflow_run_name)
            print(
                "MLflow enabled "
                f"tracking_uri={tracking_uri} experiment={args.mlflow_experiment_name}"
            )
        except Exception as exc:
            mlflow_tracking_enabled = False
            print(
                f"MLflow unavailable ({exc!s}). Continuing with MLflow disabled for this run."
            )

    if mlflow_tracking_enabled:
        try:
            _log_mlflow_siamese_params(
                target_user_id=target_user_id,
                events_path=events_path,
                output_path=output_path,
                feature_config=feature_config,
                siamese_config=siamese_config,
                training_config=training_config,
                train_size=bundle.train_size,
                validation_size=bundle.validation_size,
                test_size=bundle.test_size,
            )
            history, validation_metrics, test_metrics, biometric_analysis = _train_and_evaluate_siamese(
                trainer,
                bundle,
                skip_test_evaluation=args.skip_test_evaluation,
            )
            calibrated_training_config = replace(
                training_config,
                decision_threshold=trainer.decision_threshold,
            )
            mlflow.log_metric("calibrated_decision_threshold", trainer.decision_threshold)
            if federated_mode:
                return {
                    "model_state_dict": trainer.model.state_dict(),
                    "target_user_id": target_user_id,
                    "bank_name": bank_name,
                    "train_size": int(bundle.train_size),
                    "validation_size": int(bundle.validation_size),
                    "test_size": int(bundle.test_size),
                    "validation_metrics": asdict(validation_metrics),
                    "test_metrics": asdict(test_metrics) if test_metrics is not None else None,
                    "decision_threshold": float(trainer.decision_threshold),
                    "reference_embedding": trainer.reference_embedding,
                }
            _save_siamese_checkpoint(
                output_path=output_path,
                metrics_path=metrics_path,
                trainer=trainer,
                feature_config=feature_config,
                siamese_config=siamese_config,
                training_config=calibrated_training_config,
                bank_name=bank_name,
                target_user_id=target_user_id,
                events_path=events_path,
                bundle=bundle,
                history=history,
                validation_metrics=validation_metrics,
                test_metrics=test_metrics,
                biometric_analysis=biometric_analysis,
            )
            _log_mlflow_history(history)
            _log_mlflow_validation_metrics(validation_metrics, step=len(history["train"]))
            if test_metrics is not None:
                _log_mlflow_test_metrics(test_metrics, step=len(history["train"]))
            mlflow.log_artifact(str(output_path), artifact_path="checkpoints")
        finally:
            with suppress(Exception):
                mlflow.end_run()
    else:
        print("MLflow disabled for this run")
        history, validation_metrics, test_metrics, biometric_analysis = _train_and_evaluate_siamese(
            trainer,
            bundle,
            skip_test_evaluation=args.skip_test_evaluation,
        )
        calibrated_training_config = replace(
            training_config,
            decision_threshold=trainer.decision_threshold,
        )
        if federated_mode:
            return {
                "model_state_dict": trainer.model.state_dict(),
                "target_user_id": target_user_id,
                "bank_name": bank_name,
                "train_size": int(bundle.train_size),
                "validation_size": int(bundle.validation_size),
                "test_size": int(bundle.test_size),
                "validation_metrics": asdict(validation_metrics),
                "test_metrics": asdict(test_metrics) if test_metrics is not None else None,
                "decision_threshold": float(trainer.decision_threshold),
                "reference_embedding": trainer.reference_embedding,
            }
        _save_siamese_checkpoint(
            output_path=output_path,
            metrics_path=metrics_path,
            trainer=trainer,
            feature_config=feature_config,
            siamese_config=siamese_config,
            training_config=calibrated_training_config,
            bank_name=bank_name,
            target_user_id=target_user_id,
            events_path=events_path,
            bundle=bundle,
            history=history,
            validation_metrics=validation_metrics,
            test_metrics=test_metrics,
            biometric_analysis=biometric_analysis,
        )

    return None


def _print_history(history: dict[str, list[object]]) -> None:
    train_history = history["train"]
    validation_history = history["validation"]
    for epoch_index, (train_metrics, validation_metrics) in enumerate(
        zip(train_history, validation_history),
        start=1,
    ):
        print(
            f"Epoch {epoch_index:02d} | "
            f"train_loss={train_metrics.loss:.4f} train_acc={train_metrics.accuracy:.4f} "
            f"train_precision={train_metrics.precision:.4f} train_recall={train_metrics.recall:.4f} "
            f"train_f1={train_metrics.f1:.4f} train_eer={train_metrics.eer:.4f} | "
            f"val_loss={validation_metrics.loss:.4f} val_acc={validation_metrics.accuracy:.4f} "
            f"val_precision={validation_metrics.precision:.4f} val_recall={validation_metrics.recall:.4f} "
            f"val_f1={validation_metrics.f1:.4f} val_eer={validation_metrics.eer:.4f}"
        )


def _train_and_evaluate_siamese(
    trainer: SiameseTCNTrainer,
    bundle: object,
    *,
    skip_test_evaluation: bool = False,
) -> tuple[dict[str, list[object]], object, object | None, dict[str, object]]:
    history = SiameseLocalClient.local_train(trainer=trainer, bundle=bundle)
    _print_history(history)
    print(
        "Selected siamese_tcn checkpoint: "
        f"best_epoch={trainer.training_diagnostics['best_epoch']} "
        f"validation_eer={trainer.training_diagnostics['best_validation_eer']:.4f} "
        f"stop_reason={trainer.training_diagnostics['stop_reason']}"
    )

    validation_result = SiameseLocalClient.local_validate(
        trainer=trainer,
        validation_loader=bundle.session_val_loader,
    )
    calibrated_threshold = validation_result.threshold
    validation_metrics = validation_result.metrics
    validation_labels, validation_scores = trainer.collect_evaluation_outputs(
        bundle.session_val_loader
    )
    validation_operating_point = compute_operating_point_metrics(
        validation_labels,
        validation_scores,
        threshold=calibrated_threshold,
    )

    print(
        "Calibrated siamese_tcn validation metrics: "
        f"loss={validation_metrics.loss:.4f} "
        f"accuracy={validation_metrics.accuracy:.4f} "
        f"precision={validation_metrics.precision:.4f} "
        f"recall={validation_metrics.recall:.4f} "
        f"f1={validation_metrics.f1:.4f} "
        f"eer={validation_metrics.eer:.4f} "
        f"eer_threshold={validation_metrics.eer_threshold:.4f} "
        f"decision_threshold={calibrated_threshold:.4f} "
        f"far={validation_operating_point.far:.4f} frr={validation_operating_point.frr:.4f}"
    )
    biometric_analysis: dict[str, object] = {
        "validation_operating_point": asdict(validation_operating_point),
    }
    if skip_test_evaluation:
        print("Final test evaluation skipped for this validation-only run")
        return history, validation_metrics, None, biometric_analysis

    test_result = SiameseLocalClient.local_test(
        trainer=trainer,
        test_loader=bundle.session_test_loader,
    )
    test_metrics = test_result.metrics
    test_labels = test_result.labels
    test_probabilities = test_result.probabilities
    test_curve = compute_roc_det_curve(test_labels, test_probabilities)
    operating_point = compute_operating_point_metrics(
        test_labels, test_probabilities, threshold=calibrated_threshold
    )
    eer_operating_point = compute_operating_point_metrics(
        test_labels, test_probabilities, threshold=test_metrics.eer_threshold
    )
    biometric_analysis.update({
        "operating_points": {
            "decision_threshold": asdict(operating_point),
            "eer_threshold": asdict(eer_operating_point),
        },
        "test_curves": {
            "roc": {
                "thresholds": test_curve.thresholds,
                "fpr": test_curve.fpr,
                "tpr": test_curve.tpr,
            },
            "det": {
                "thresholds": test_curve.thresholds,
                "fpr": test_curve.fpr,
                "fnr": test_curve.fnr,
            },
        },
    })
    print(
        "Final siamese_tcn test metrics: "
        f"loss={test_metrics.loss:.4f} "
        f"accuracy={test_metrics.accuracy:.4f} "
        f"precision={test_metrics.precision:.4f} "
        f"recall={test_metrics.recall:.4f} "
        f"f1={test_metrics.f1:.4f} "
        f"eer={test_metrics.eer:.4f} "
        f"eer_threshold={test_metrics.eer_threshold:.4f} "
        f"decision_threshold={calibrated_threshold:.4f} "
        f"far={operating_point.far:.4f} frr={operating_point.frr:.4f}"
    )
    return history, validation_metrics, test_metrics, biometric_analysis


def _save_siamese_checkpoint(
    *,
    output_path: Path,
    metrics_path: Path,
    trainer: SiameseTCNTrainer,
    feature_config: MouseSequenceFeatureConfig,
    siamese_config: SiameseTCNModelConfig,
    training_config: MouseAuthenticationTrainingConfig,
    bank_name: str,
    target_user_id: str,
    events_path: Path,
    bundle: object,
    history: dict[str, list[object]],
    validation_metrics: object,
    test_metrics: object | None,
    biometric_analysis: dict[str, object],
) -> None:
    if trainer.reference_embedding is None:
        raise RuntimeError(
            "SiameseTCNTrainer.reference_embedding is None; call fit() before saving."
        )
    checkpoint = {
        "model_type": "siamese_tcn",
        "bank_name": bank_name,
        "target_user_id": target_user_id,
        "events_path": str(events_path),
        "feature_config": asdict(feature_config),
        "siamese_model_config": asdict(siamese_config),
        "training_config": asdict(training_config),
        "training_diagnostics": trainer.training_diagnostics,
        "model_state_dict": trainer.model.state_dict(),
        "timing_scaler_mean": bundle.timing_scaler.mean,
        "timing_scaler_std": bundle.timing_scaler.std,
        "movement_scaler_mean": bundle.movement_scaler.mean,
        "movement_scaler_std": bundle.movement_scaler.std,
        "reference_embedding": trainer.reference_embedding,
        "validation_metrics": asdict(validation_metrics),
        "test_metrics": asdict(test_metrics) if test_metrics is not None else None,
        "biometric_analysis": biometric_analysis,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_path)
    _save_metrics_json(
        output_path=output_path,
        metrics_path=metrics_path,
        bank_name=bank_name,
        target_user_id=target_user_id,
        events_path=events_path,
        feature_config=feature_config,
        siamese_config=siamese_config,
        training_config=training_config,
        bundle=bundle,
        history=history,
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        biometric_analysis=biometric_analysis,
        training_diagnostics=trainer.training_diagnostics,
    )
    print(f"Saved siamese_tcn checkpoint to: {output_path}")


def _save_metrics_json(
    *,
    output_path: Path,
    metrics_path: Path,
    bank_name: str,
    target_user_id: str,
    events_path: Path,
    feature_config: MouseSequenceFeatureConfig,
    siamese_config: SiameseTCNModelConfig,
    training_config: MouseAuthenticationTrainingConfig,
    bundle: object,
    history: dict[str, list[object]],
    validation_metrics: object,
    test_metrics: object | None,
    biometric_analysis: dict[str, object],
    training_diagnostics: dict[str, int | float | bool | str],
) -> Path:
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": "siamese_tcn",
        "bank_name": bank_name,
        "target_user_id": target_user_id,
        "events_path": str(events_path),
        "checkpoint_path": str(output_path),
        "feature_config": asdict(feature_config),
        "siamese_model_config": asdict(siamese_config),
        "training_config": asdict(training_config),
        "training_diagnostics": training_diagnostics,
        "train_size": int(bundle.train_size),
        "validation_size": int(bundle.validation_size),
        "test_size": int(bundle.test_size),
        "history": {
            "train": [asdict(metrics) for metrics in history["train"]],
            "validation": [asdict(metrics) for metrics in history["validation"]],
        },
        "final_validation": asdict(validation_metrics),
        "final_test": asdict(test_metrics) if test_metrics is not None else None,
        "biometric_analysis": biometric_analysis,
        "final": asdict(test_metrics) if test_metrics is not None else None,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return metrics_path


def _log_mlflow_siamese_params(
    *,
    target_user_id: str,
    events_path: Path,
    output_path: Path,
    feature_config: MouseSequenceFeatureConfig,
    siamese_config: SiameseTCNModelConfig,
    training_config: MouseAuthenticationTrainingConfig,
    train_size: int,
    validation_size: int,
    test_size: int,
) -> None:
    params: dict[str, object] = {
        "model_type": "siamese_tcn",
        "target_user_id": target_user_id,
        "events_path": str(events_path),
        "output_path": str(output_path),
        "train_size": train_size,
        "validation_size": validation_size,
        "test_size": test_size,
        "max_sequence_length": feature_config.max_sequence_length,
        "min_sequence_length": feature_config.min_sequence_length,
        "timing_feature_count": len(feature_config.timing_features),
        "movement_feature_count": len(feature_config.movement_features),
        "tcn_channels": ",".join(str(c) for c in siamese_config.tcn_channels),
        "tcn_kernel_size": siamese_config.kernel_size,
        "tcn_embed_dim": siamese_config.embed_dim,
        "dropout": siamese_config.dropout,
        "contrastive_margin": siamese_config.contrastive_margin,
        "batch_size": training_config.batch_size,
        "learning_rate": training_config.learning_rate,
        "weight_decay": training_config.weight_decay,
        "epochs": training_config.epochs,
        "validation_fraction": training_config.validation_fraction,
        "random_seed": training_config.random_seed,
        "split_seed": (
            training_config.random_seed
            if training_config.split_seed is None
            else training_config.split_seed
        ),
        "max_validation_far": (
            "f1" if training_config.max_validation_far is None else training_config.max_validation_far
        ),
        "decision_threshold": training_config.decision_threshold,
        "device": training_config.device,
    }
    mlflow.log_params(params)


def _log_mlflow_history(history: dict[str, list[object]]) -> None:
    for epoch_index, (train_metrics, validation_metrics) in enumerate(
        zip(history["train"], history["validation"]),
        start=1,
    ):
        mlflow.log_metrics(
            {
                "train_loss": train_metrics.loss,
                "train_accuracy": train_metrics.accuracy,
                "train_precision": train_metrics.precision,
                "train_recall": train_metrics.recall,
                "train_f1": train_metrics.f1,
                "train_eer": train_metrics.eer,
                "train_eer_threshold": train_metrics.eer_threshold,
                "val_loss": validation_metrics.loss,
                "val_accuracy": validation_metrics.accuracy,
                "val_precision": validation_metrics.precision,
                "val_recall": validation_metrics.recall,
                "val_f1": validation_metrics.f1,
                "val_eer": validation_metrics.eer,
                "val_eer_threshold": validation_metrics.eer_threshold,
            },
            step=epoch_index,
        )


def _log_mlflow_validation_metrics(validation_metrics: object, *, step: int) -> None:
    mlflow.log_metrics(
        {
            "best_val_loss": validation_metrics.loss,
            "best_val_accuracy": validation_metrics.accuracy,
            "best_val_precision": validation_metrics.precision,
            "best_val_recall": validation_metrics.recall,
            "best_val_f1": validation_metrics.f1,
            "best_val_eer": validation_metrics.eer,
            "best_val_eer_threshold": validation_metrics.eer_threshold,
        },
        step=step,
    )


def _log_mlflow_test_metrics(test_metrics: object, *, step: int) -> None:
    mlflow.log_metrics(
        {
            "test_loss": test_metrics.loss,
            "test_accuracy": test_metrics.accuracy,
            "test_precision": test_metrics.precision,
            "test_recall": test_metrics.recall,
            "test_f1": test_metrics.f1,
            "test_eer": test_metrics.eer,
            "test_eer_threshold": test_metrics.eer_threshold,
        },
        step=step,
    )


if __name__ == "__main__":
    raise SystemExit(main())
