from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import torch

from app.agents.biometric.mouse_authentication.bilstm_cnn_model import MouseAuthenticationModel
from app.agents.biometric.mouse_authentication.bilstm_cnn_trainer import MouseAuthenticationTrainer
from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationModelConfig,
    MouseAuthenticationTrainingConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.metrics import (
    compute_classification_metrics,
    compute_equal_error_rate,
    compute_operating_point_metrics,
)
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import SiameseDataBundle, SiameseTCNTrainer
from app.agents.federated_learning.biometric.thresholding import (
    apply_threshold,
    compute_eer_threshold,
    compute_far_constrained_threshold,
    compute_optimal_threshold,
)
from app.agents.federated_learning.biometric.policy import fit_quality_event_count_cutoff


@dataclass(frozen=True)
class EvaluationArtifacts:
    split_name: str
    metrics: dict[str, float]
    diagnostics: dict[str, Any]
    labels: np.ndarray
    probabilities: np.ndarray


@dataclass(frozen=True)
class ThresholdCalibrationArtifacts:
    threshold: float
    payload: dict[str, Any]
    validation_artifacts: EvaluationArtifacts


def fit_score_calibrator(labels: np.ndarray, scores: np.ndarray) -> dict[str, Any]:
    """Fit a small validation-only Platt calibrator for a bounded model score."""
    labels = _assert_binary_labels(labels)
    scores = _assert_probabilities(scores)
    if np.unique(labels).size < 2:
        return {"method": "identity", "reason": "single_validation_class"}
    calibrator = LogisticRegression(solver="lbfgs", random_state=0)
    calibrator.fit(scores.reshape(-1, 1), labels.astype(np.int32))
    return {
        "method": "platt_logistic",
        "coef": float(calibrator.coef_[0, 0]),
        "intercept": float(calibrator.intercept_[0]),
    }


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    eer, threshold = compute_equal_error_rate(labels.astype(np.float32), scores.astype(np.float32))
    return {"eer": float(eer), "eer_threshold": float(threshold)}


def compute_far_frr(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float]:
    op = compute_operating_point_metrics(
        labels.astype(np.float32),
        scores.astype(np.float32),
        threshold=float(threshold),
    )
    return {"far": float(op.far), "frr": float(op.frr), "threshold": float(op.threshold)}


def _safe_roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    if np.unique(labels).size < 2:
        return 0.0
    return float(roc_auc_score(labels.astype(np.int32), scores.astype(np.float32)))


def _assert_binary_labels(labels: np.ndarray) -> np.ndarray:
    values = labels.astype(np.float32)
    unique = np.unique(values)
    if unique.size == 0:
        raise AssertionError("labels must not be empty")
    if not set(unique.tolist()).issubset({0.0, 1.0}):
        raise AssertionError(f"labels must be binary {{0,1}}; got {unique.tolist()}")
    return values


def _assert_probabilities(scores: np.ndarray) -> np.ndarray:
    values = scores.astype(np.float32)
    if values.size == 0:
        raise AssertionError("probabilities must not be empty")
    if not np.isfinite(values).all():
        raise AssertionError("probabilities must be finite")
    lower = float(values.min())
    upper = float(values.max())
    if lower < -1e-6 or upper > 1.0 + 1e-6:
        raise AssertionError(f"probabilities must be in [0,1]; got min={lower:.6f}, max={upper:.6f}")
    return np.clip(values, 0.0, 1.0)


def _build_metric_payload(
    *,
    labels: np.ndarray,
    scores: np.ndarray,
    loss: float,
    decision_threshold: float,
) -> dict[str, float]:
    labels = _assert_binary_labels(labels)
    scores = _assert_probabilities(scores)
    accuracy, precision, recall, f1 = compute_classification_metrics(
        labels.astype(np.float32),
        scores.astype(np.float32),
        decision_threshold=decision_threshold,
    )
    eer_payload = compute_eer(scores, labels)
    far_frr = compute_far_frr(scores, labels, threshold=decision_threshold)

    return {
        "loss": float(loss),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": _safe_roc_auc(labels, scores),
        "eer": float(eer_payload["eer"]),
        "eer_threshold": float(eer_payload["eer_threshold"]),
        "far": float(far_frr["far"]),
        "frr": float(far_frr["frr"]),
        "decision_threshold": float(decision_threshold),
    }


def _probability_stats(probabilities: np.ndarray) -> dict[str, float]:
    return {
        "min": float(np.min(probabilities)),
        "max": float(np.max(probabilities)),
        "mean": float(np.mean(probabilities)),
        "std": float(np.std(probabilities)),
    }


def _build_diagnostics(
    *,
    round_index: int,
    bank_name: str,
    split_name: str,
    threshold: float,
    labels: np.ndarray,
    probabilities: np.ndarray,
    metrics: dict[str, float],
) -> dict[str, Any]:
    predictions = apply_threshold(probabilities, threshold)
    positive_predictions = int(predictions.sum())
    negative_predictions = int(len(predictions) - positive_predictions)
    collapse = positive_predictions == 0 or float(metrics["recall"]) == 0.0
    if collapse:
        print(
            "Prediction collapse detected in federated evaluation "
            f"round={round_index} bank={bank_name} split={split_name} threshold={threshold:.4f}"
        )
    return {
        "round": int(round_index),
        "bank": bank_name,
        "split": split_name,
        "threshold": float(threshold),
        "probability_stats": _probability_stats(probabilities),
        "prediction_counts": {
            "positive": positive_predictions,
            "negative": negative_predictions,
        },
        "collapse_detected": bool(collapse),
    }


def _save_score_distribution(
    *,
    labels: np.ndarray,
    probabilities: np.ndarray,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    genuine = probabilities[labels == 1.0]
    impostor = probabilities[labels == 0.0]
    plt.figure(figsize=(8, 5))
    if impostor.size:
        plt.hist(impostor, bins=20, alpha=0.6, label="impostor", color="#d95f02")
    if genuine.size:
        plt.hist(genuine, bins=20, alpha=0.6, label="genuine", color="#1b9e77")
    plt.xlabel("Probability")
    plt.ylabel("Count")
    plt.title("Score Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _save_confusion_matrix(
    *,
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    predictions = apply_threshold(probabilities, threshold)
    tp = int(np.sum((predictions == 1.0) & (labels == 1.0)))
    tn = int(np.sum((predictions == 0.0) & (labels == 0.0)))
    fp = int(np.sum((predictions == 1.0) & (labels == 0.0)))
    fn = int(np.sum((predictions == 0.0) & (labels == 1.0)))
    matrix = np.asarray([[tn, fp], [fn, tp]], dtype=np.int32)
    plt.figure(figsize=(4, 4))
    plt.imshow(matrix, cmap="Blues")
    plt.xticks([0, 1], ["pred 0", "pred 1"])
    plt.yticks([0, 1], ["true 0", "true 1"])
    plt.title("Confusion Matrix")
    for row in range(2):
        for col in range(2):
            plt.text(col, row, str(matrix[row, col]), ha="center", va="center", color="black")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def _build_bilstm_trainer(
    *,
    model_weights: dict[str, torch.Tensor],
    feature_config: MouseSequenceFeatureConfig,
    bilstm_config: MouseAuthenticationModelConfig,
    training_config: MouseAuthenticationTrainingConfig,
) -> MouseAuthenticationTrainer:
    model = MouseAuthenticationModel(
        timing_input_dim=len(feature_config.timing_features),
        movement_input_dim=len(feature_config.movement_features),
        config=bilstm_config,
    )
    model.load_state_dict(model_weights, strict=True)
    return MouseAuthenticationTrainer(model=model, config=training_config)


def _score_bilstm_split(
    *,
    trainer: MouseAuthenticationTrainer,
    data_bundle: Any,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    loader_map = {
        "train": data_bundle.train_loader,
        "validation": data_bundle.validation_loader,
        "test": data_bundle.test_loader,
    }
    loader = loader_map[split_name]
    labels, scores = trainer.collect_evaluation_outputs(loader)
    loss = float(trainer.evaluate(loader).loss)
    return labels, scores, loss


def _build_siamese_trainer(
    *,
    model_weights: dict[str, torch.Tensor],
    feature_config: MouseSequenceFeatureConfig,
    siamese_config: SiameseTCNModelConfig,
    training_config: MouseAuthenticationTrainingConfig,
    data_bundle: SiameseDataBundle,
) -> SiameseTCNTrainer:
    model = SiameseTCNModel(
        input_dim=len(feature_config.timing_features) + len(feature_config.movement_features),
        config=siamese_config,
    )
    model.load_state_dict(model_weights, strict=True)
    trainer = SiameseTCNTrainer(model=model, config=training_config)
    trainer._reference_embedding = trainer.compute_reference_embedding(
        data_bundle.train_sequences,
        data_bundle.train_lengths,
        data_bundle.train_labels,
    )
    return trainer


def _score_siamese_training_bundle(
    *,
    trainer: SiameseTCNTrainer,
    data_bundle: SiameseDataBundle,
) -> tuple[np.ndarray, np.ndarray, float]:
    model = trainer.model
    device = next(model.parameters()).device
    sequences = torch.as_tensor(data_bundle.train_sequences, dtype=torch.float32, device=device)
    lengths = torch.as_tensor(data_bundle.train_lengths, dtype=torch.int64, device=device)
    labels = data_bundle.train_labels.astype(np.float32)
    with torch.inference_mode():
        embeddings = model.encode(sequences, lengths).detach().cpu().numpy().astype(np.float32)
    embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
    ref = trainer.reference_embedding
    if ref is None:
        raise RuntimeError("Reference embedding must be available for Siamese scoring")
    ref = np.nan_to_num(ref.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    scores = np.nan_to_num(((embeddings @ ref) + 1.0) / 2.0, nan=0.5, posinf=1.0, neginf=0.0)
    scores = np.clip(scores.astype(np.float32), 0.0, 1.0)
    loss = float(np.mean((scores - labels) ** 2))
    return labels, scores.astype(np.float32), loss


def _score_siamese_split(
    *,
    trainer: SiameseTCNTrainer,
    data_bundle: SiameseDataBundle,
    split_name: str,
) -> tuple[np.ndarray, np.ndarray, float]:
    if split_name == "train":
        return _score_siamese_training_bundle(trainer=trainer, data_bundle=data_bundle)
    loader_map = {
        "validation": data_bundle.session_val_loader,
        "test": data_bundle.session_test_loader,
    }
    loader = loader_map[split_name]
    labels, scores = trainer.collect_evaluation_outputs(loader)
    loss = float(trainer.evaluate(loader).loss)
    return labels, scores, loss


def calibrate_bank_threshold(
    *,
    round_index: int,
    bank_name: str,
    model_type: str,
    model_weights: dict[str, torch.Tensor],
    feature_config: MouseSequenceFeatureConfig,
    bilstm_config: MouseAuthenticationModelConfig,
    siamese_config: SiameseTCNModelConfig,
    training_config: MouseAuthenticationTrainingConfig,
    data_bundle: Any,
    default_threshold: float = 0.5,
    quality_review_rate: float | None = None,
) -> ThresholdCalibrationArtifacts:
    normalized = model_type.strip().lower()
    if normalized == "bilstm_cnn":
        trainer = _build_bilstm_trainer(
            model_weights=model_weights,
            feature_config=feature_config,
            bilstm_config=bilstm_config,
            training_config=training_config,
        )
        labels, probabilities, loss = _score_bilstm_split(
            trainer=trainer,
            data_bundle=data_bundle,
            split_name="validation",
        )
    elif normalized == "siamese_tcn":
        if not isinstance(data_bundle, SiameseDataBundle):
            raise TypeError("Siamese evaluation requires SiameseDataBundle")
        trainer = _build_siamese_trainer(
            model_weights=model_weights,
            feature_config=feature_config,
            siamese_config=siamese_config,
            training_config=training_config,
            data_bundle=data_bundle,
        )
        labels, probabilities, loss = _score_siamese_split(
            trainer=trainer,
            data_bundle=data_bundle,
            split_name="validation",
        )
    else:
        raise ValueError("model_type must be one of: bilstm_cnn, siamese_tcn")

    if training_config.max_validation_far is None:
        threshold_result = compute_optimal_threshold(labels, probabilities, default=default_threshold)
    else:
        threshold_result = compute_far_constrained_threshold(
            labels, probabilities, max_far=training_config.max_validation_far
        )
    metrics = _build_metric_payload(
        labels=labels,
        scores=probabilities,
        loss=float(loss),
        decision_threshold=float(threshold_result.threshold),
    )
    diagnostics = _build_diagnostics(
        round_index=round_index,
        bank_name=bank_name,
        split_name="validation",
        threshold=float(threshold_result.threshold),
        labels=_assert_binary_labels(labels),
        probabilities=_assert_probabilities(probabilities),
        metrics=metrics,
    )
    payload = {
        "bank": bank_name,
        "round": int(round_index),
        "calibration_split": "validation",
        "decision_threshold": float(threshold_result.threshold),
        "eer_threshold": float(compute_eer_threshold(labels, probabilities)),
        "recovery_used": bool(threshold_result.recovery_used),
        "source": threshold_result.source,
        "positive_predictions": int(threshold_result.positive_predictions),
        "max_validation_far": training_config.max_validation_far,
        "confidence_calibration": fit_score_calibrator(labels, probabilities),
        "preprocessing": {
            "method": "bank_training_scaler_v1",
            "timing_features": list(feature_config.timing_features),
            "movement_features": list(feature_config.movement_features),
            "timing_mean": data_bundle.timing_scaler.mean.tolist(),
            "timing_std": data_bundle.timing_scaler.std.tolist(),
            "movement_mean": data_bundle.movement_scaler.mean.tolist(),
            "movement_std": data_bundle.movement_scaler.std.tolist(),
            "validation_fraction": training_config.validation_fraction,
            "heldout_validation_fraction": training_config.heldout_validation_fraction,
            "split_seed": (
                training_config.random_seed
                if training_config.split_seed is None
                else training_config.split_seed
            ),
        },
    }
    if quality_review_rate is not None:
        validation_dataset = (
            data_bundle.session_val_loader.dataset
            if normalized == "siamese_tcn"
            else data_bundle.validation_loader.dataset
        )
        event_counts = getattr(validation_dataset, "_event_counts", None)
        if event_counts is None:
            raise TypeError("Validation dataset does not expose raw session event counts")
        quality_cutoff = fit_quality_event_count_cutoff(
            event_counts.detach().cpu().numpy(),
            target_review_rate=quality_review_rate,
        )
        payload.update(quality_cutoff)
    return ThresholdCalibrationArtifacts(
        threshold=float(threshold_result.threshold),
        payload=payload,
        validation_artifacts=EvaluationArtifacts(
            split_name="validation",
            metrics=metrics,
            diagnostics=diagnostics,
            labels=_assert_binary_labels(labels),
            probabilities=_assert_probabilities(probabilities),
        ),
    )


def evaluate_model_split(
    *,
    round_index: int,
    bank_name: str,
    split_name: str,
    model_type: str,
    model_weights: dict[str, torch.Tensor],
    feature_config: MouseSequenceFeatureConfig,
    bilstm_config: MouseAuthenticationModelConfig,
    siamese_config: SiameseTCNModelConfig,
    training_config: MouseAuthenticationTrainingConfig,
    data_bundle: Any,
    decision_threshold: float,
) -> EvaluationArtifacts:
    normalized = model_type.strip().lower()
    if normalized == "bilstm_cnn":
        trainer = _build_bilstm_trainer(
            model_weights=model_weights,
            feature_config=feature_config,
            bilstm_config=bilstm_config,
            training_config=training_config,
        )
        labels, scores, loss = _score_bilstm_split(
            trainer=trainer,
            data_bundle=data_bundle,
            split_name=split_name,
        )
    elif normalized == "siamese_tcn":
        if not isinstance(data_bundle, SiameseDataBundle):
            raise TypeError("Siamese evaluation requires SiameseDataBundle")
        trainer = _build_siamese_trainer(
            model_weights=model_weights,
            feature_config=feature_config,
            siamese_config=siamese_config,
            training_config=training_config,
            data_bundle=data_bundle,
        )
        trainer._decision_threshold = float(decision_threshold)
        labels, scores, loss = _score_siamese_split(
            trainer=trainer,
            data_bundle=data_bundle,
            split_name=split_name,
        )
    else:
        raise ValueError("model_type must be one of: bilstm_cnn, siamese_tcn")

    labels = _assert_binary_labels(labels)
    scores = _assert_probabilities(scores)
    metrics = _build_metric_payload(
        labels=labels,
        scores=scores,
        loss=float(loss),
        decision_threshold=float(decision_threshold),
    )
    diagnostics = _build_diagnostics(
        round_index=round_index,
        bank_name=bank_name,
        split_name=split_name,
        threshold=float(decision_threshold),
        labels=labels,
        probabilities=scores,
        metrics=metrics,
    )
    return EvaluationArtifacts(
        split_name=split_name,
        metrics=metrics,
        diagnostics=diagnostics,
        labels=labels,
        probabilities=scores,
    )


def save_bank_evaluation_artifacts(
    *,
    output_dir: Path,
    evaluation: EvaluationArtifacts,
) -> None:
    figures_dir = output_dir / "figures"
    if evaluation.split_name != "test":
        return
    _save_score_distribution(
        labels=evaluation.labels,
        probabilities=evaluation.probabilities,
        output_path=figures_dir / "score_distribution.png",
    )
    _save_confusion_matrix(
        labels=evaluation.labels,
        probabilities=evaluation.probabilities,
        threshold=float(evaluation.metrics["decision_threshold"]),
        output_path=figures_dir / "confusion_matrix.png",
    )


def evaluate_model(
    *,
    model_type: str,
    model_weights: dict[str, torch.Tensor],
    feature_config: MouseSequenceFeatureConfig,
    bilstm_config: MouseAuthenticationModelConfig,
    siamese_config: SiameseTCNModelConfig,
    training_config: MouseAuthenticationTrainingConfig,
    data_bundle: Any,
    decision_threshold: float,
    reference_embedding: np.ndarray | None = None,
) -> dict[str, float]:
    return evaluate_model_split(
        round_index=0,
        bank_name="unknown",
        split_name="test",
        model_type=model_type,
        model_weights=model_weights,
        feature_config=feature_config,
        bilstm_config=bilstm_config,
        siamese_config=siamese_config,
        training_config=training_config,
        data_bundle=data_bundle,
        decision_threshold=decision_threshold,
    ).metrics
