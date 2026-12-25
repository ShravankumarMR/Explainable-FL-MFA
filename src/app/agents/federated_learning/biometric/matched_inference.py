from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from app.agents.biometric.mouse_authentication.bilstm_cnn_model import MouseAuthenticationModel
from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationModelConfig,
    MouseAuthenticationTrainingConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.data import (
    _build_session_samples,
    apply_feature_scaler,
)
from app.agents.biometric.mouse_authentication.paths import resolve_bank_paths
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import (
    reference_embedding_from_embeddings,
)
from app.agents.federated_learning.biometric.anomaly import (
    TemporalSequenceAutoencoder,
    score_independent_anomaly,
)
from app.agents.federated_learning.biometric.fl_client import FederatedBiometricClient
from app.agents.federated_learning.biometric.inference_service import (
    _bank_feature_scalers,
    _apply_confidence_calibration,
)
from app.agents.federated_learning.biometric.matched_evaluation import (
    _check_run,
    _file_sha256,
    _read_json,
    _scaler_sha256,
    _state_sha256,
    _verify_bundle,
    _load_weights,
)
from app.agents.federated_learning.biometric.personalization import personalize_model
from app.agents.federated_learning.biometric.policy import (
    PolicyThresholds,
    apply_policy,
    fit_quality_event_count_cutoff,
    session_quality_score,
)
from app.agents.federated_learning.biometric.run_artifacts import latest_round

_BANKS = ("bank_a", "bank_b")
_CONDITIONS = ("global", "blend", "finetune")
_POLICY_VARIANTS = (
    "similarity_only",
    "independent_anomaly",
    "independent_three_signal",
)


def _read_result(path: Path) -> dict[str, Any]:
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read matched result JSON '{path}': {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"Matched result must be a JSON object: {path}")
    return result


def _json_sha256(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def _validate_provenance(
    artifact: dict[str, Any],
    *,
    expected: dict[str, Any],
    state_dict: dict[str, torch.Tensor],
    artifact_name: str,
) -> bool:
    provenance = artifact.get("provenance")
    if provenance is None:
        return False
    if not isinstance(provenance, dict):
        raise ValueError(f"Invalid provenance in {artifact_name}")
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise ValueError(f"{artifact_name} provenance mismatch for '{key}'")
    if provenance.get("model_state_sha256") != _state_sha256(state_dict):
        raise ValueError(f"{artifact_name} model state hash does not match its provenance")
    return True


def _build_validation_bundle(
    *,
    bank_name: str,
    target_user_id: str,
    project_root: Path,
    config: dict[str, Any],
    model_type: str,
    round_index: int,
    split_seed: int,
) -> tuple[Any, MouseAuthenticationTrainingConfig, MouseSequenceFeatureConfig]:
    paths = resolve_bank_paths(bank_name=bank_name, project_root=project_root)
    if (
        paths.bank_data_dir.resolve().name != bank_name
        or paths.events_path.resolve().parent != paths.bank_data_dir.resolve()
    ):
        raise ValueError(f"Resolved events path is not bank-local for {bank_name}")
    if not paths.events_path.is_file():
        raise FileNotFoundError(f"Bank-local mouse events are missing: {paths.events_path}")

    features = MouseSequenceFeatureConfig()
    training = MouseAuthenticationTrainingConfig(
        epochs=int(config["local_epochs"]),
        learning_rate=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        early_stopping_patience=int(config["early_stopping_patience"]),
        early_stopping_min_delta=float(config["early_stopping_min_delta"]),
        heldout_validation_fraction=config.get("heldout_validation_fraction"),
        max_validation_far=config.get("max_validation_far"),
        random_seed=int(config["random_seed"]),
        split_seed=split_seed,
    )
    client = FederatedBiometricClient(
        bank_name=bank_name,
        target_user_id=target_user_id,
        model_type=model_type,
        feature_config=features,
        bilstm_config=MouseAuthenticationModelConfig(),
        siamese_config=SiameseTCNModelConfig(),
        training_config=training,
        project_root=project_root,
        fl_loss=str(config["fl_loss"]),
    )
    if client.events_path.resolve() != paths.events_path.resolve():
        raise ValueError(f"Federated client resolved unexpected bank data for {bank_name}")
    bundle = client._build_data_bundle(
        random_seed=int(config["random_seed"]) + round_index + 100,
        split_seed=split_seed,
    )
    return bundle, training, features


def _load_state_dict(path: Path, *, round_index: int, model_type: str) -> dict[str, torch.Tensor]:
    try:
        artifact = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError) as exc:
        raise ValueError(f"Unable to load private model artifact '{path}': {exc}") from exc
    if not isinstance(artifact, dict):
        raise ValueError(f"Private model artifact must be a mapping: {path}")
    if artifact.get("round") != round_index:
        raise ValueError(f"Private model artifact round does not match selected result: {path}")
    if artifact.get("model_type") != model_type:
        raise ValueError(f"Private model artifact model_type does not match selected run: {path}")
    state = artifact.get("model_state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"Private model artifact has no model_state_dict: {path}")
    return artifact


def _make_model(model_type: str, features: MouseSequenceFeatureConfig) -> torch.nn.Module:
    if model_type == "siamese_tcn":
        return SiameseTCNModel(
            input_dim=len(features.all_features),
            config=SiameseTCNModelConfig(),
        )
    if model_type == "bilstm_cnn":
        return MouseAuthenticationModel(
            timing_input_dim=len(features.timing_features),
            movement_input_dim=len(features.movement_features),
            config=MouseAuthenticationModelConfig(),
        )
    raise ValueError("Matched inference supports model_type 'siamese_tcn' or 'bilstm_cnn'")


def _calibration_threshold(artifact: dict[str, Any], path: Path) -> tuple[dict[str, Any], float]:
    calibration = artifact.get("calibration")
    if not isinstance(calibration, dict):
        raise ValueError(f"Condition calibration is missing from private artifact: {path}")
    try:
        threshold = float(calibration["decision_threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Condition calibration threshold is invalid: {path}") from exc
    maximum = float(np.nextafter(np.float32(1.0), np.float32(np.inf)))
    if not math.isfinite(threshold) or not 0.0 <= threshold <= maximum:
        raise ValueError(f"Condition calibration threshold is outside [0, 1]: {path}")
    confidence_calibration = calibration.get("confidence_calibration")
    if confidence_calibration is not None:
        if not isinstance(confidence_calibration, dict):
            raise ValueError(f"Condition confidence calibration is invalid: {path}")
        method = confidence_calibration.get("method", "identity")
        if method not in {"identity", "platt_logistic"}:
            raise ValueError(f"Unsupported condition confidence calibration '{method}': {path}")
        if method == "platt_logistic":
            try:
                coef = float(confidence_calibration["coef"])
                intercept = float(confidence_calibration["intercept"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Platt confidence calibration is incomplete: {path}") from exc
            if not math.isfinite(coef) or not math.isfinite(intercept):
                raise ValueError(f"Platt confidence calibration is non-finite: {path}")
    return calibration, threshold


def _check_calibration_scalers(
    calibration: dict[str, Any],
    *,
    features: MouseSequenceFeatureConfig,
    expected_scaler_sha256: str,
    path: Path,
) -> None:
    scalers = _bank_feature_scalers(calibration, features)
    if scalers is None:
        raise ValueError(f"Condition calibration is missing bank training scalers: {path}")
    scaler_payload = {
        "timing_mean": np.asarray(scalers[0].mean, dtype=np.float32).tolist(),
        "timing_std": np.asarray(scalers[0].std, dtype=np.float32).tolist(),
        "movement_mean": np.asarray(scalers[1].mean, dtype=np.float32).tolist(),
        "movement_std": np.asarray(scalers[1].std, dtype=np.float32).tolist(),
    }
    if _json_sha256(scaler_payload) != expected_scaler_sha256:
        raise ValueError(f"Condition calibration scalers differ from bank validation scalers: {path}")


def _training_sequences(
    bundle: Any, model_type: str
) -> tuple[torch.Tensor, torch.Tensor]:
    if model_type == "siamese_tcn":
        sequences = torch.as_tensor(bundle.train_sequences, dtype=torch.float32)
        lengths = torch.as_tensor(bundle.train_lengths, dtype=torch.int64)
        labels = np.asarray(bundle.train_labels, dtype=np.float32)
    else:
        dataset = bundle.train_loader.dataset
        sequences = torch.cat((dataset._timing_sequences, dataset._movement_sequences), dim=-1)
        lengths = dataset._lengths
        labels = dataset._labels.detach().cpu().numpy().astype(np.float32)
    genuine = torch.as_tensor(labels == 1.0, dtype=torch.bool)
    if not torch.any(genuine):
        raise ValueError("No genuine training enrollment sessions exist for the selected target")
    return sequences[genuine], lengths[genuine]


def _score_model(
    model: torch.nn.Module,
    *,
    model_type: str,
    features: MouseSequenceFeatureConfig,
    query: torch.Tensor,
    query_length: int,
    genuine_training: torch.Tensor,
    genuine_lengths: torch.Tensor,
    batch_size: int,
) -> float:
    length_tensor = torch.tensor([query_length], dtype=torch.int64)
    with torch.inference_mode():
        if model_type == "siamese_tcn":
            genuine_embeddings = torch.cat([
                model.encode(
                    genuine_training[start : start + batch_size],
                    genuine_lengths[start : start + batch_size],
                )
                for start in range(0, len(genuine_training), batch_size)
            ])
            reference = reference_embedding_from_embeddings(
                genuine_embeddings.detach().cpu().numpy().astype(np.float32)
            )
            query_embedding = model.encode(query, length_tensor).cpu().numpy()
            similarities = (query_embedding @ reference).astype(np.float32)
            return float(np.clip((similarities + 1.0) / 2.0, 0.0, 1.0)[0])

        timing_count = len(features.timing_features)
        logits = model(query[:, :, :timing_count], query[:, :, timing_count:], length_tensor)
        score = float(torch.sigmoid(logits).reshape(-1)[0].item())
    return float(np.clip(score, 0.0, 1.0))


def _reason_for(
    variant: str,
    *,
    score: float,
    threshold: float,
    anomaly_score: float,
    anomaly_threshold: float,
    quality_score: float,
    quality_threshold: float,
) -> str:
    if variant == "independent_three_signal" and quality_score < quality_threshold:
        return "quality_below_validation_cutoff"
    if score < threshold:
        return "similarity_below_validation_threshold"
    if variant != "similarity_only" and anomaly_score > anomaly_threshold:
        return "independent_anomaly_above_validation_threshold"
    return "all_applicable_thresholds_met"


def _policy_actions(
    *,
    score: float,
    threshold: float,
    anomaly_score: float,
    anomaly_threshold: float,
    quality_score: float,
    quality_threshold: float,
) -> dict[str, dict[str, str]]:
    scores = np.asarray([score], dtype=np.float64)
    thresholds = PolicyThresholds(
        similarity=threshold,
        anomaly=anomaly_threshold,
        quality=quality_threshold,
    )
    actions: dict[str, dict[str, str]] = {}
    for variant in _POLICY_VARIANTS:
        result = apply_policy(
            scores,
            np.asarray([anomaly_score], dtype=np.float64),
            np.asarray([quality_score], dtype=np.float64),
            thresholds=thresholds,
            variant=variant,
        )
        actions[variant] = {
            "action": result.actions[0],
            "reason": _reason_for(
                variant,
                score=score,
                threshold=threshold,
                anomaly_score=anomaly_score,
                anomaly_threshold=anomaly_threshold,
                quality_score=quality_score,
                quality_threshold=quality_threshold,
            ),
        }
    return actions


def _quality_cutoff(
    *,
    artifacts: list[dict[str, Any]],
    validation_counts: np.ndarray,
    target_review_rate: float,
    bank_thresholds: dict[str, Any],
) -> tuple[dict[str, Any], bool]:
    reconstructed = fit_quality_event_count_cutoff(
        validation_counts,
        target_review_rate=target_review_rate,
    )
    recorded_values: list[dict[str, Any]] = []
    for artifact in artifacts:
        nested_calibration = artifact.get("calibration")
        for value in (
            artifact.get("quality_cutoff"),
            nested_calibration.get("quality_cutoff")
            if isinstance(nested_calibration, dict)
            else None,
        ):
            if isinstance(value, dict):
                recorded_values.append(value)
            elif value is not None:
                raise ValueError("Private quality cutoff metadata must be a mapping")
        if isinstance(nested_calibration, dict) and "event_count_cutoff" in nested_calibration:
            recorded_values.append(
                {
                    "event_count_cutoff": nested_calibration["event_count_cutoff"],
                    "target_review_rate": target_review_rate,
                }
            )
    if "event_count_cutoff" in bank_thresholds:
        recorded_values.append(bank_thresholds)
    if not recorded_values:
        return reconstructed, True
    expected_cutoff = int(reconstructed["event_count_cutoff"])
    for recorded in recorded_values:
        try:
            cutoff = int(recorded["event_count_cutoff"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Private quality cutoff metadata has no valid event_count_cutoff") from exc
        if cutoff != expected_cutoff:
            raise ValueError(
                "Stored quality cutoff differs from the cutoff reconstructed from bank validation sessions"
            )
        recorded_rate = recorded.get("target_review_rate")
        if recorded_rate is not None and not np.isclose(
            float(recorded_rate), target_review_rate, rtol=0.0, atol=1e-12
        ):
            raise ValueError("Stored quality cutoff review rate differs from the selected run config")
    return {
        **reconstructed,
        **recorded_values[0],
        "event_count_cutoff": expected_cutoff,
    }, False


def score_matched_session(
    *,
    project_root: Path,
    run_root: Path,
    private_root: Path,
    result_path: Path,
    bank_name: str,
    target_user_id: str,
    sample_user_id: str,
    session_id: str,
    split: str,
    condition: str,
    policy_variant: str,
) -> dict[str, Any]:
    """Score one bank-local session against the recorded target and matched models."""
    project = Path(project_root).resolve()
    run = Path(run_root).resolve()
    private = Path(private_root).resolve()
    result_file = Path(result_path).resolve()
    if bank_name not in _BANKS:
        raise ValueError(f"bank_name must be one of: {', '.join(_BANKS)}")
    if condition not in _CONDITIONS:
        raise ValueError(f"condition must be one of: {', '.join(_CONDITIONS)}")
    if policy_variant not in _POLICY_VARIANTS:
        raise ValueError(f"policy_variant must be one of: {', '.join(_POLICY_VARIANTS)}")
    normalized_split = str(split).strip().lower()
    if normalized_split not in {"training", "validation", "test"}:
        raise ValueError("split must be one of: training, validation, test")
    if not all(str(value).strip() for value in (target_user_id, sample_user_id, session_id)):
        raise ValueError("target_user_id, sample_user_id, and session_id must be non-empty")
    if private == run or private in run.parents or run in private.parents:
        raise ValueError("Bank-private artifacts must use a separate root from the federated run")
    if not result_file.is_file():
        raise FileNotFoundError(f"Matched result JSON not found: {result_file}")
    if not run.is_dir():
        raise FileNotFoundError(f"Federated run root not found: {run}")

    summary = _read_json(run / "federated_run_summary.json")
    config = summary.get("config")
    if not isinstance(config, dict):
        raise ValueError("Federated run summary is missing its config")
    targets = {
        bank: config.get(f"{bank}_target_user_id")
        for bank in _BANKS
    }
    validated_config = _check_run(
        summary,
        {bank: str(targets[bank] or "") for bank in _BANKS},
        final_test=False,
    )
    if targets.get(bank_name) != target_user_id:
        raise ValueError(
            f"target_user_id '{target_user_id}' does not match the recorded {bank_name} target"
        )

    result = _read_result(result_file)
    try:
        result_round = int(result["round"])
        result_model_type = str(result["model_type"])
        expected_checkpoint_sha256 = str(result["global_checkpoint_sha256"])
        bank_conditions = result["banks"][bank_name]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Matched result must include round, model_type, global_checkpoint_sha256, and bank condition metrics"
        ) from exc
    if not isinstance(bank_conditions, dict) or any(
        name not in bank_conditions for name in _CONDITIONS
    ):
        raise ValueError(f"Matched result is missing {bank_name} condition metrics")
    round_index = latest_round(run)
    if result_round != round_index:
        raise ValueError(
            f"Matched result round {result_round} does not match latest completed run round {round_index}"
        )
    if result_model_type != validated_config.get("model_type"):
        raise ValueError("Matched result model_type does not match the selected federated run")
    expected_seed = int(validated_config["random_seed"])
    split_seed = validated_config.get("split_seed")
    split_seed = expected_seed if split_seed is None else int(split_seed)
    if result.get("initialization_type") != summary.get("initialization_type"):
        raise ValueError("Matched result initialization_type does not match the selected run")
    if result.get("random_seed") != expected_seed or result.get("split_seed") != split_seed:
        raise ValueError("Matched result random/split seeds do not match the selected run")
    if result.get("evaluation_split") not in {"validation", "test"}:
        raise ValueError("Matched result has an unsupported evaluation_split")

    global_checkpoint = run / f"round_{round_index}" / "global" / "model.pt"
    if not global_checkpoint.is_file():
        raise FileNotFoundError(f"Global source checkpoint not found: {global_checkpoint}")
    source_checkpoint_sha256 = _file_sha256(global_checkpoint)
    if expected_checkpoint_sha256 != source_checkpoint_sha256:
        raise ValueError("Matched result global checkpoint hash does not match the selected run")
    global_weights = _load_weights(
        global_checkpoint,
        round_index,
        _make_model(result_model_type, MouseSequenceFeatureConfig()),
    )
    try:
        blend_alpha = float(result["blend_alpha"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Matched result is missing a valid blend alpha") from exc
    if not math.isfinite(blend_alpha) or not 0.0 <= blend_alpha <= 1.0:
        raise ValueError("Matched result blend alpha must be in [0, 1]")
    local_weights = _load_weights(
        run / f"round_{round_index}" / bank_name / "model.pt",
        round_index,
        _make_model(result_model_type, MouseSequenceFeatureConfig()),
    )
    blended_weights = personalize_model(global_weights, local_weights, blend_alpha)
    for key, tensor in global_weights.items():
        if not tensor.is_floating_point():
            blended_weights[key] = tensor.clone()

    bundle, training, features = _build_validation_bundle(
        bank_name=bank_name,
        target_user_id=target_user_id,
        project_root=project,
        config=validated_config,
        model_type=result_model_type,
        round_index=round_index,
        split_seed=split_seed,
    )

    round_dir = run / f"round_{round_index}"
    bank_dir = round_dir / bank_name
    threshold_path = bank_dir / "thresholds.json"
    if not threshold_path.is_file():
        raise FileNotFoundError(f"Bank validation threshold artifact not found: {threshold_path}")
    bank_thresholds = _read_json(threshold_path)
    _verify_bundle(
        bundle,
        bank_thresholds,
        bank=bank_name,
        round_index=round_index,
        features=features,
        training=training,
    )
    scalers = _bank_feature_scalers(bank_thresholds, features)
    if scalers is None:
        raise ValueError(f"Bank training scalers are unavailable in {threshold_path}")
    expected_scaler_sha256 = _scaler_sha256(bundle)
    threshold_artifact_sha256 = _file_sha256(threshold_path)

    events_path = resolve_bank_paths(bank_name=bank_name, project_root=project).events_path
    if not events_path.is_file():
        raise FileNotFoundError(f"Bank-local mouse events are missing: {events_path}")
    events = pd.read_csv(events_path)
    if "user_id" not in events.columns:
        raise ValueError(f"Bank-local events have no user_id column: {events_path}")
    query_target_id = "__matched_inference_unlabeled_query__"
    known_user_ids = set(events["user_id"].astype(str))
    while query_target_id in known_user_ids:
        query_target_id += "_"
    query_samples = _build_session_samples(
        events,
        target_user_id=query_target_id,
        feature_config=features,
        bank_name=bank_name,
        allowed_splits=(normalized_split,),
    )
    query_sample = next(
        (
            sample for sample in query_samples
            if sample.user_id == str(sample_user_id)
            and sample.session_id == str(session_id)
            and sample.split == normalized_split
        ),
        None,
    )
    if query_sample is None:
        raise ValueError(
            f"Session '{session_id}' for sample user '{sample_user_id}' is unavailable "
            f"in {bank_name} split '{normalized_split}' or has fewer than "
            f"{features.min_sequence_length} events"
        )

    timing_scaler, movement_scaler = scalers
    query_timing = apply_feature_scaler(
        query_sample.timing_sequence, query_sample.length, timing_scaler
    )
    query_movement = apply_feature_scaler(
        query_sample.movement_sequence, query_sample.length, movement_scaler
    )
    query = torch.from_numpy(
        np.nan_to_num(
            np.concatenate((query_timing, query_movement), axis=-1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    ).unsqueeze(0)
    genuine_training, genuine_lengths = _training_sequences(bundle, result_model_type)
    validation_dataset = (
        bundle.session_val_loader.dataset
        if result_model_type == "siamese_tcn"
        else bundle.validation_loader.dataset
    )
    validation_counts = validation_dataset._event_counts.detach().cpu().numpy().astype(np.int64)
    requested_rate = validated_config.get("quality_review_rate")
    target_review_rate = 0.10 if requested_rate is None else float(requested_rate)
    if not 0.0 < target_review_rate < 1.0:
        raise ValueError("Run quality_review_rate must be in (0, 1)")

    provenance_expected = {
        "bank": bank_name,
        "target_user_id": target_user_id,
        "round": round_index,
        "model_type": result_model_type,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "threshold_artifact_sha256": threshold_artifact_sha256,
        "scaler_sha256": expected_scaler_sha256,
        "split": {
            "calibration_split": "validation",
            "split_seed": split_seed,
            "validation_fraction": training.validation_fraction,
            "heldout_validation_fraction": training.heldout_validation_fraction,
        },
    }
    warnings: list[str] = []
    if requested_rate is None:
        warnings.append(
            "Run summary has no quality_review_rate; matched evaluation's 0.10 default "
            "is used to validate the bank-local validation event-count cutoff."
        )
    private_bank_dir = private / bank_name
    if private_bank_dir.resolve().parent != private:
        raise ValueError(f"Private artifact directory must remain bank-local: {private_bank_dir}")
    loaded_conditions: dict[str, dict[str, Any]] = {}
    for model_condition in _CONDITIONS:
        private_model_path = private_bank_dir / f"{model_condition}_model.pt"
        if private_model_path.resolve().parent != private_bank_dir.resolve():
            raise ValueError(f"Private model artifact escaped its bank directory: {private_model_path}")
        if not private_model_path.is_file():
            raise FileNotFoundError(
                f"Bank-private {model_condition} model artifact not found: {private_model_path}"
            )
        private_model = _load_state_dict(
            private_model_path,
            round_index=round_index,
            model_type=result_model_type,
        )
        if private_model.get("condition") != model_condition:
            raise ValueError(
                f"Private model condition mismatch in {private_model_path}: "
                f"expected '{model_condition}'"
            )
        state = private_model["model_state_dict"]
        provenance = dict(provenance_expected, condition=model_condition)
        if not _validate_provenance(
            private_model,
            expected=provenance,
            state_dict=state,
            artifact_name=str(private_model_path),
        ):
            if model_condition in {"global", "blend"}:
                warnings.append(
                    f"Legacy {model_condition} model artifact has no provenance manifest; "
                    "its calibration and target linkage are unverified, although its weights "
                    "are checked against the selected source run."
                )
            else:
                warnings.append(
                    f"Legacy {model_condition} model artifact has no provenance manifest; "
                    "its source-checkpoint/model-condition linkage is unverified."
                )
        expected_weights = (
            global_weights if model_condition == "global"
            else blended_weights if model_condition == "blend"
            else None
        )
        if expected_weights is not None and (
            state.keys() != expected_weights.keys()
            or any(
                not isinstance(state[key], torch.Tensor)
                or not torch.equal(state[key], value)
                for key, value in expected_weights.items()
            )
        ):
            raise ValueError(f"Private {model_condition} model does not match the selected source run")
        calibration, model_threshold = _calibration_threshold(private_model, private_model_path)
        if (
            calibration.get("bank") != bank_name
            or calibration.get("round") != round_index
            or calibration.get("calibration_split") != "validation"
        ):
            raise ValueError(f"Private {model_condition} calibration provenance is incompatible")
        _check_calibration_scalers(
            calibration,
            features=features,
            expected_scaler_sha256=expected_scaler_sha256,
            path=private_model_path,
        )
        if calibration.get("preprocessing", {}).get("split_seed") != split_seed:
            raise ValueError(f"Private {model_condition} calibration split seed does not match run")
        calibration_preprocessing = calibration["preprocessing"]
        if (
            calibration_preprocessing.get("validation_fraction") != training.validation_fraction
            or calibration_preprocessing.get("heldout_validation_fraction")
            != training.heldout_validation_fraction
        ):
            raise ValueError(
                f"Private {model_condition} calibration split metadata does not match run"
            )
        model = _make_model(result_model_type, features)
        try:
            model.load_state_dict(state, strict=True)
        except (RuntimeError, ValueError) as exc:
            raise ValueError(
                f"Private {model_condition} model state is incompatible with {result_model_type}"
            ) from exc
        model.eval()
        score = _score_model(
            model,
            model_type=result_model_type,
            features=features,
            query=query,
            query_length=query_sample.length,
            genuine_training=genuine_training,
            genuine_lengths=genuine_lengths,
            batch_size=training.batch_size,
        )
        loaded_conditions[model_condition] = {
            "artifact": private_model,
            "calibration": calibration,
            "model_threshold": model_threshold,
            "score": score,
        }

    anomaly_path = private_bank_dir / "independent_anomaly.pt"
    if anomaly_path.resolve().parent != private_bank_dir.resolve():
        raise ValueError(f"Private anomaly artifact escaped its bank directory: {anomaly_path}")
    if not anomaly_path.is_file():
        raise FileNotFoundError(f"Bank-private independent anomaly artifact not found: {anomaly_path}")
    try:
        anomaly_artifact = torch.load(anomaly_path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError) as exc:
        raise ValueError(f"Unable to load independent anomaly artifact '{anomaly_path}': {exc}") from exc
    if not isinstance(anomaly_artifact, dict):
        raise ValueError(f"Independent anomaly artifact must be a mapping: {anomaly_path}")
    anomaly_preprocessing = anomaly_artifact.get("preprocessing")
    if not isinstance(anomaly_preprocessing, dict):
        raise ValueError(f"Independent anomaly preprocessing is missing: {anomaly_path}")
    for name, scaler in (("timing", timing_scaler), ("movement", movement_scaler)):
        for suffix, actual in (("mean", scaler.mean), ("std", scaler.std)):
            try:
                recorded = np.asarray(anomaly_preprocessing[f"{name}_{suffix}"], dtype=np.float32)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Independent anomaly {name} {suffix} scaler is missing: {anomaly_path}"
                ) from exc
            if not np.array_equal(recorded, np.asarray(actual, dtype=np.float32)):
                raise ValueError(
                    f"Independent anomaly {name} {suffix} scaler differs from bank validation: "
                    f"{anomaly_path}"
                )
    anomaly_state = anomaly_artifact.get("model_state_dict")
    if not isinstance(anomaly_state, dict) or not anomaly_state:
        raise ValueError(f"Independent anomaly model state is missing: {anomaly_path}")
    anomaly_provenance_expected = dict(provenance_expected, condition="independent_anomaly")
    if not _validate_provenance(
        anomaly_artifact,
        expected=anomaly_provenance_expected,
        state_dict=anomaly_state,
        artifact_name=str(anomaly_path),
    ):
        warnings.append(
            "Legacy independent anomaly artifact has no provenance manifest; "
            "its target/model linkage is unverified although bank scalers were reconstructed."
        )
    try:
        anomaly_threshold_payload = anomaly_artifact["threshold"]
        anomaly_threshold = float(anomaly_threshold_payload["threshold"])
        input_dim = int(anomaly_artifact["input_dim"])
        hidden_dim = int(anomaly_artifact.get("hidden_dim", 32))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Independent anomaly threshold/model metadata is invalid: {anomaly_path}") from exc
    if (
        anomaly_artifact.get("model") != "temporal_sequence_autoencoder"
        or anomaly_threshold_payload.get("method") != "validation_genuine_mad_v1"
        or input_dim != len(features.all_features)
        or not math.isfinite(anomaly_threshold)
        or anomaly_threshold < 0.0
    ):
        raise ValueError(f"Independent anomaly artifact is incompatible: {anomaly_path}")
    anomaly_model = TemporalSequenceAutoencoder(input_dim=input_dim, hidden_dim=hidden_dim)
    try:
        anomaly_model.load_state_dict(anomaly_state, strict=True)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Independent anomaly model state is incompatible: {anomaly_path}") from exc
    anomaly_model.eval()
    anomaly_score = float(
        score_independent_anomaly(
            anomaly_model,
            query,
            torch.tensor([query_sample.length], dtype=torch.int64),
        )[0]
    )

    quality_metadata, quality_was_reconstructed = _quality_cutoff(
        artifacts=[
            item["artifact"] for item in loaded_conditions.values()
        ] + [anomaly_artifact],
        validation_counts=validation_counts,
        target_review_rate=target_review_rate,
        bank_thresholds=bank_thresholds,
    )
    if quality_was_reconstructed:
        warnings.append(
            "Legacy artifacts have no stored validation quality cutoff; it was reconstructed "
            "from the selected target's bank-local validation event counts."
        )
    quality_cutoff = int(quality_metadata["event_count_cutoff"])
    quality_score, quality_reasons = session_quality_score(
        query_sample.event_count,
        minimum_quality_events=quality_cutoff,
        quality_threshold=1.0,
    )
    quality_threshold = 1.0
    condition_results: dict[str, dict[str, Any]] = {}
    for model_condition, values in loaded_conditions.items():
        current_score = float(values["score"])
        confidence, calibration_method = _apply_confidence_calibration(
            current_score, values["calibration"]
        )
        policy_actions = _policy_actions(
            score=current_score,
            threshold=float(values["model_threshold"]),
            anomaly_score=anomaly_score,
            anomaly_threshold=anomaly_threshold,
            quality_score=quality_score,
            quality_threshold=quality_threshold,
        )
        condition_results[model_condition] = {
            "raw_score": current_score,
            "confidence_score": float(confidence),
            "confidence_calibration": calibration_method,
            "model_threshold": float(values["model_threshold"]),
            "action": policy_actions[policy_variant]["action"],
            "reason": policy_actions[policy_variant]["reason"],
            "policy_actions": policy_actions,
        }
        confidence_metadata = values["calibration"].get("confidence_calibration")
        if (
            calibration_method == "identity"
            and (
                not isinstance(confidence_metadata, dict)
                or confidence_metadata.get("method") is None
            )
        ):
            warnings.append(
                f"Legacy {model_condition} calibration has no confidence calibrator; "
                "identity confidence is being used."
            )
    selected_result = condition_results[condition]
    selected_artifact = loaded_conditions[condition]["artifact"]
    if selected_artifact.get("quality_cutoff") is None and not (
        isinstance(selected_artifact.get("calibration"), dict)
        and selected_artifact["calibration"].get("quality_cutoff") is not None
    ):
        warnings.append(
            f"Legacy {condition} artifact has no stored quality cutoff; "
            "the cutoff was reconstructed and checked against bank-local validation event counts."
        )

    legacy_provenance = any("provenance manifest" in warning for warning in warnings)
    return {
        "raw_score": selected_result["raw_score"],
        "confidence_score": selected_result["confidence_score"],
        "confidence_calibration": selected_result["confidence_calibration"],
        "anomaly_score": anomaly_score,
        "anomaly_threshold": anomaly_threshold,
        "quality_score": quality_score,
        "quality_threshold": quality_threshold,
        "quality_cutoff": quality_cutoff,
        "quality_review_rate": target_review_rate,
        "quality_reasons": list(quality_reasons),
        "event_count": int(query_sample.event_count),
        "action": selected_result["action"],
        "reason": selected_result["reason"],
        "policy_actions": selected_result["policy_actions"],
        "model_type": result_model_type,
        "condition": condition,
        "bank_name": bank_name,
        "target_user_id": target_user_id,
        "sample_user_id": str(sample_user_id),
        "session_id": str(session_id),
        "split": normalized_split,
        "round": round_index,
        "model_threshold": selected_result["model_threshold"],
        "raw_threshold": selected_result["model_threshold"],
        "similarity_threshold": selected_result["model_threshold"],
        "condition_comparison": condition_results,
        "warnings": list(dict.fromkeys(warnings)),
        "provenance": {
            "status": (
                "verified_with_legacy_unverified_artifacts"
                if legacy_provenance
                else "verified"
            ),
            "matched_result_sha256": _file_sha256(result_file),
            "source_checkpoint_sha256": source_checkpoint_sha256,
            "threshold_artifact_sha256": threshold_artifact_sha256,
            "private_model_artifact_sha256": _file_sha256(
                private_bank_dir / f"{condition}_model.pt"
            ),
            "independent_anomaly_artifact_sha256": _file_sha256(anomaly_path),
            "scaler_sha256": expected_scaler_sha256,
            "bank": bank_name,
            "target_user_id": target_user_id,
            "split": normalized_split,
            "validation_split_seed": split_seed,
            "round": round_index,
            "model_type": result_model_type,
            "condition": condition,
            "quality_cutoff_source": (
                "bank_private_validation_artifact"
                if not quality_was_reconstructed
                else "reconstructed_bank_validation_bundle"
            ),
        },
    }
