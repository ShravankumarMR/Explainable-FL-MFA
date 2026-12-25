from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from app.agents.biometric.mouse_authentication.bilstm_cnn_model import MouseAuthenticationModel
from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationModelConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.data import (
    FeatureScaler,
    _build_session_samples,
    apply_feature_scaler,
    split_genuine_training_indices,
)
from app.agents.biometric.mouse_authentication.paths import find_project_root, resolve_bank_paths
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import (
    reference_embedding_from_embeddings,
)
from app.agents.federated_learning.biometric.policy import (
    PolicyThresholds,
    apply_policy,
    fit_anomaly_threshold,
    session_quality_score,
)
from app.agents.federated_learning.biometric.explainability import explain_feature_channels
from app.agents.federated_learning.biometric.secure_aggregation import clamp_batch_norm_variances
from app.agents.federated_learning.biometric.run_artifacts import latest_round as _latest_round

_logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BiometricSample:
    bank_name: str
    user_id: str
    session_id: str
    split: str
    event_count: int


def _run_root(project_root: Path, model_type: str) -> Path:
    return project_root / "outputs" / f"biometric_fl_{model_type}"


def _resolve_run_root(project_root: Path, model_type: str, run_root: str | Path | None) -> Path:
    if run_root is None:
        return _run_root(project_root, model_type)
    candidate = Path(run_root)
    return candidate if candidate.is_absolute() else project_root / candidate


def _apply_confidence_calibration(score: float, payload: dict[str, Any]) -> tuple[float, str]:
    calibration = payload.get("confidence_calibration", {})
    if calibration.get("method") == "platt_logistic":
        logit = float(calibration["coef"]) * score + float(calibration["intercept"])
        confidence = 1.0 / (1.0 + float(np.exp(-np.clip(logit, -60.0, 60.0))))
        return confidence, "platt_logistic"
    return score, str(calibration.get("method", "identity"))


def _training_genuine_samples(samples: list[Any]) -> list[Any]:
    return [
        sample for sample in samples
        if sample.label == 1 and sample.split == "training"
    ]


def _bank_feature_scalers(
    payload: dict[str, Any], feature_config: MouseSequenceFeatureConfig
) -> tuple[FeatureScaler, FeatureScaler] | None:
    if "preprocessing" not in payload:
        _logger.warning(
            "Legacy biometric threshold lacks training scalers; runtime preprocessing "
            "does not match threshold calibration. Retrain and recalibrate the run."
        )
        return None
    preprocessing = payload["preprocessing"]
    if not isinstance(preprocessing, dict) or preprocessing.get("method") != "bank_training_scaler_v1":
        raise ValueError("Unsupported biometric preprocessing metadata")

    def load_scaler(name: str, features: tuple[str, ...]) -> FeatureScaler:
        if preprocessing.get(f"{name}_features") != list(features):
            raise ValueError(f"{name} preprocessing features do not match model configuration")
        try:
            mean = np.asarray(preprocessing[f"{name}_mean"], dtype=np.float32)
            std = np.asarray(preprocessing[f"{name}_std"], dtype=np.float32)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {name} preprocessing scaler") from exc
        if (
            mean.shape != (len(features),)
            or std.shape != mean.shape
            or not np.isfinite(mean).all()
            or not np.isfinite(std).all()
            or np.any(std <= 0)
        ):
            raise ValueError(f"Invalid {name} preprocessing scaler")
        return FeatureScaler(mean=mean, std=std)

    return (
        load_scaler("timing", feature_config.timing_features),
        load_scaler("movement", feature_config.movement_features),
    )


def _calibration_enrollment_samples(samples: list[Any], payload: dict[str, Any]) -> list[Any]:
    preprocessing = payload["preprocessing"]
    try:
        validation_fraction = float(preprocessing["validation_fraction"])
        heldout_fraction = preprocessing["heldout_validation_fraction"]
        split_seed = preprocessing["split_seed"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Invalid biometric enrollment split metadata") from exc
    if (
        not 0.0 < validation_fraction < 1.0
        or type(split_seed) is not int
        or split_seed < 0
        or (
            heldout_fraction is not None
            and (
                not isinstance(heldout_fraction, (int, float))
                or not 0.0 < heldout_fraction < 1.0
            )
        )
    ):
        raise ValueError("Invalid biometric enrollment split metadata")
    genuine = _training_genuine_samples(samples)
    if heldout_fraction is not None:
        return genuine
    indices, _ = split_genuine_training_indices(
        np.arange(len(genuine)), validation_fraction, np.random.default_rng(split_seed)
    )
    return [genuine[int(index)] for index in np.sort(indices)]


def list_samples(bank_name: str, *, project_root: Path | None = None) -> list[BiometricSample]:
    root = project_root or find_project_root(Path(__file__))
    paths = resolve_bank_paths(bank_name=bank_name, project_root=root)
    if not paths.events_path.exists():
        return []
    events = pd.read_csv(paths.events_path)
    return [
        BiometricSample(
            bank_name=bank_name,
            user_id=str(user_id),
            session_id=str(session_id),
            split=str(split),
            event_count=len(session),
        )
        for (split, user_id, session_id), session in events.groupby(
            ["split", "user_id", "session_id"], sort=False
        )
        if len(session) >= 8
    ]


def _model_and_threshold(
    *,
    bank_name: str,
    model_scope: str,
    model_type: str,
    project_root: Path,
    run_root: str | Path | None = None,
) -> tuple[torch.nn.Module, float, int, Path, dict[str, Any]]:
    resolved_run_root = _resolve_run_root(project_root, model_type, run_root)
    round_index = _latest_round(resolved_run_root)
    model_bank = "global" if model_scope == "central" else bank_name
    model_path = resolved_run_root / f"round_{round_index}" / model_bank / "model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"Model artifact not found: {model_path}")
    threshold_path = resolved_run_root / f"round_{round_index}" / bank_name / "thresholds.json"
    if not threshold_path.is_file():
        raise FileNotFoundError(f"Bank threshold artifact not found: {threshold_path}")
    payload: dict[str, Any] = json.loads(threshold_path.read_text(encoding="utf-8"))
    threshold = float(payload["decision_threshold"])

    raw = torch.load(model_path, map_location="cpu", weights_only=False)
    state_dict = raw.get("model_state_dict", raw)
    state_dict, clamped_variance_values = clamp_batch_norm_variances(state_dict)
    feature_config = MouseSequenceFeatureConfig()
    if model_type == "siamese_tcn":
        model: torch.nn.Module = SiameseTCNModel(
            input_dim=len(feature_config.all_features), config=SiameseTCNModelConfig()
        )
    elif model_type == "bilstm_cnn":
        model = MouseAuthenticationModel(
            timing_input_dim=len(feature_config.timing_features),
            movement_input_dim=len(feature_config.movement_features),
            config=MouseAuthenticationModelConfig(),
        )
    else:
        raise ValueError("model_type must be one of: bilstm_cnn, siamese_tcn")
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    payload["batch_norm_variance_values_clamped"] = clamped_variance_values
    return model, threshold, round_index, model_path, payload


def score_sample(
    *,
    bank_name: str,
    model_scope: str,
    model_type: str,
    user_id: str,
    session_id: str,
    policy_variant: str = "similarity_only",
    run_root: str | Path | None = None,
    project_root: Path | None = None,
    explain: bool = False,
) -> dict[str, Any]:
    root = project_root or find_project_root(Path(__file__))
    paths = resolve_bank_paths(bank_name=bank_name, project_root=root)
    events = pd.read_csv(paths.events_path)
    target_events = events[events["user_id"].astype(str) == str(user_id)]
    if target_events.empty:
        raise ValueError(f"User '{user_id}' is not available in {bank_name}")

    feature_config = MouseSequenceFeatureConfig()
    samples = _build_session_samples(
        target_events,
        target_user_id=str(user_id),
        feature_config=feature_config,
        bank_name=bank_name,
    )
    selected = next((sample for sample in samples if sample.session_id == session_id), None)
    if selected is None:
        raise ValueError(f"Session '{session_id}' is not available for user '{user_id}'")

    model, threshold, round_index, model_path, payload = _model_and_threshold(
        bank_name=bank_name,
        model_scope=model_scope,
        model_type=model_type,
        project_root=root,
        run_root=run_root,
    )
    scalers = _bank_feature_scalers(payload, feature_config)
    enrollment_samples = (
        _training_genuine_samples(samples)
        if scalers is None
        else _calibration_enrollment_samples(samples, payload)
    )
    if not enrollment_samples:
        raise ValueError(f"No genuine training enrollment sessions found for user '{user_id}'")
    if scalers is None:
        genuine_timing = np.concatenate(
            [sample.timing_sequence[: sample.length] for sample in enrollment_samples], axis=0
        )
        genuine_movement = np.concatenate(
            [sample.movement_sequence[: sample.length] for sample in enrollment_samples], axis=0
        )
        timing_mean = genuine_timing.mean(axis=0)
        timing_std = np.maximum(genuine_timing.std(axis=0), 1e-6)
        movement_mean = genuine_movement.mean(axis=0)
        movement_std = np.maximum(genuine_movement.std(axis=0), 1e-6)
        timing = (selected.timing_sequence - timing_mean) / timing_std
        movement = (selected.movement_sequence - movement_mean) / movement_std
        enrollment_timing = np.stack(
            [(sample.timing_sequence - timing_mean) / timing_std for sample in enrollment_samples]
        )
        enrollment_movement = np.stack(
            [(sample.movement_sequence - movement_mean) / movement_std for sample in enrollment_samples]
        )
        preprocessing_method = "legacy_enrollment_scaler"
    else:
        timing_scaler, movement_scaler = scalers
        timing = apply_feature_scaler(selected.timing_sequence, selected.length, timing_scaler)
        movement = apply_feature_scaler(selected.movement_sequence, selected.length, movement_scaler)
        enrollment_timing = np.stack(
            [apply_feature_scaler(sample.timing_sequence, sample.length, timing_scaler) for sample in enrollment_samples]
        )
        enrollment_movement = np.stack(
            [apply_feature_scaler(sample.movement_sequence, sample.length, movement_scaler) for sample in enrollment_samples]
        )
        preprocessing_method = "bank_training_scaler_v1"
    timing_tensor = torch.from_numpy(np.nan_to_num(timing, nan=0.0, posinf=0.0, neginf=0.0)).unsqueeze(0)
    movement_tensor = torch.from_numpy(np.nan_to_num(movement, nan=0.0, posinf=0.0, neginf=0.0)).unsqueeze(0)
    length_tensor = torch.tensor([selected.length], dtype=torch.int64)

    with torch.no_grad():
        if model_type == "siamese_tcn":
            sample_embedding = model.encode(
                torch.cat([timing_tensor, movement_tensor], dim=-1), length_tensor
            )
            genuine_timing_tensor = torch.from_numpy(enrollment_timing)
            genuine_movement_tensor = torch.from_numpy(enrollment_movement)
            genuine_lengths = torch.tensor(
                [sample.length for sample in enrollment_samples], dtype=torch.int64
            )
            genuine_inputs = torch.cat([genuine_timing_tensor, genuine_movement_tensor], dim=-1)
            reference_embeddings = torch.cat([
                model.encode(genuine_inputs[start : start + 32], genuine_lengths[start : start + 32])
                for start in range(0, len(enrollment_samples), 32)
            ])
            if scalers is None:
                reference = torch.nn.functional.normalize(reference_embeddings.mean(dim=0, keepdim=True), dim=-1)
                score = float(torch.sum(sample_embedding * reference, dim=-1).item() + 1.0) / 2.0
            else:
                reference_array = reference_embedding_from_embeddings(reference_embeddings.cpu().numpy())
                reference = torch.from_numpy(reference_array).unsqueeze(0)
                similarities = (sample_embedding.cpu().numpy() @ reference_array).astype(np.float32)
                score = float(np.clip((similarities + 1.0) / 2.0, 0.0, 1.0)[0])
            reference_distance = torch.clamp(
                1.0 - torch.sum(reference_embeddings * reference, dim=-1),
                min=0.0,
            )
            sample_distance = torch.clamp(
                1.0 - torch.sum(sample_embedding * reference, dim=-1),
                min=0.0,
            )
            genuine_distances = reference_distance.detach().cpu().numpy()
            anomaly_distance = float(sample_distance.item())
        else:
            logits = model(timing_tensor, movement_tensor, length_tensor)
            score = float(torch.sigmoid(logits).item())
            sample_descriptor = np.concatenate(
                (timing[: selected.length].mean(axis=0), movement[: selected.length].mean(axis=0))
            )
            enrollment_descriptors = []
            for index, sample in enumerate(enrollment_samples):
                normalized_timing = enrollment_timing[index, : sample.length]
                normalized_movement = enrollment_movement[index, : sample.length]
                enrollment_descriptors.append(
                    np.concatenate(
                        (
                            normalized_timing.mean(axis=0),
                            normalized_movement.mean(axis=0),
                        )
                    )
                )
            enrollment_center = np.mean(np.stack(enrollment_descriptors), axis=0)
            genuine_distances = np.linalg.norm(
                np.stack(enrollment_descriptors) - enrollment_center, axis=1
            )
            anomaly_distance = float(np.linalg.norm(sample_descriptor - enrollment_center))
    score = max(0.0, min(1.0, score))
    anomaly_profile = fit_anomaly_threshold(np.asarray(genuine_distances, dtype=np.float64))
    quality_event_cutoff = payload.get("event_count_cutoff")
    if quality_event_cutoff is None:
        quality_score, quality_reasons = session_quality_score(selected.event_count)
        quality_threshold = 0.75
    else:
        quality_score, quality_reasons = session_quality_score(
            selected.event_count,
            minimum_quality_events=int(quality_event_cutoff),
            quality_threshold=1.0,
        )
        quality_threshold = 1.0
    confidence, calibration_method = _apply_confidence_calibration(score, payload)
    decision_threshold = float(threshold)
    policy_thresholds = PolicyThresholds(
        similarity=decision_threshold,
        anomaly=float(anomaly_profile["threshold"]),
        quality=quality_threshold,
        override_similarity=min(1.0, decision_threshold + 0.15),
    )
    policy_result = apply_policy(
        np.asarray([score], dtype=np.float64),
        np.asarray([anomaly_distance], dtype=np.float64),
        np.asarray([quality_score], dtype=np.float64),
        thresholds=policy_thresholds,
        variant=policy_variant,
    )
    policy_action = policy_result.actions[0]
    decision = {
        "allow": "Authenticated",
        "trigger_mfa": "Additional verification required",
        "manual_review": "Review required",
    }[policy_action]
    initialization_type = "unknown"
    summary_path = _resolve_run_root(root, model_type, run_root) / "federated_run_summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            initialization_type = str(
                summary.get("initialization_type")
                or summary.get("transfer_learning", {}).get("initialization_type", "unknown")
            )
        except (OSError, json.JSONDecodeError):
            pass
    shap_explanation = None
    if explain:
        query = torch.cat([timing_tensor, movement_tensor], dim=-1)[0].numpy()
        enrollment = np.nan_to_num(
            np.concatenate([enrollment_timing, enrollment_movement], axis=-1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        def predict_confidence(sequences: np.ndarray) -> np.ndarray:
            predictions: list[float] = []
            with torch.no_grad():
                for start in range(0, len(sequences), 16):
                    batch = torch.from_numpy(sequences[start : start + 16])
                    lengths = torch.full((len(batch),), selected.length, dtype=torch.int64)
                    if model_type == "siamese_tcn":
                        embeddings = model.encode(batch, lengths)
                        scores = ((embeddings @ reference.T).squeeze(-1) + 1.0) / 2.0
                    else:
                        timing_count = len(feature_config.timing_features)
                        scores = torch.sigmoid(
                            model(batch[:, :, :timing_count], batch[:, :, timing_count:], lengths)
                        )
                    predictions.extend(
                        _apply_confidence_calibration(
                            float(np.clip(value, 0.0, 1.0)), payload
                        )[0]
                        for value in scores.numpy()
                    )
            return np.asarray(predictions)

        shap_explanation = explain_feature_channels(
            query=query,
            length=selected.length,
            enrollment=enrollment,
            enrollment_lengths=[sample.length for sample in enrollment_samples],
            feature_names=feature_config.all_features,
            predict=predict_confidence,
        )
        if not np.isclose(shap_explanation["explained_confidence"], confidence, atol=1e-6):
            raise ValueError("SHAP prediction does not match the scored session")
    return {
        "bank_name": bank_name,
        "model_scope": model_scope,
        "model_type": model_type,
        "round": round_index,
        "model_path": str(model_path),
        "user_id": str(user_id),
        "session_id": str(session_id),
        "score": score,
        "confidence_score": confidence,
        "confidence_calibration": calibration_method,
        "preprocessing": preprocessing_method,
        "confidence_margin": score - decision_threshold,
        "initialization_type": initialization_type,
        "threshold": decision_threshold,
        "decision": decision,
        "policy_variant": policy_variant,
        "policy_action": policy_action,
        "biometric_score": score,
        "anomaly_score": anomaly_distance,
        "anomaly_threshold": float(anomaly_profile["threshold"]),
        "session_quality": quality_score,
        "quality_reasons": list(quality_reasons),
        "event_count": int(selected.event_count),
        "shap_explanation": shap_explanation,
    }
