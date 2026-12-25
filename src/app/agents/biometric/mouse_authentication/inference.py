"""Checkpoint-backed inference for mouse authentication models.

This module provides two public functions:

* :func:`load_checkpoint` — deserialise a ``.pt`` file produced by the
  biometric training CLI, reconstruct the model, and cache it in process
  memory so repeated calls pay only the disk-read cost once per file.
  Both ``bilstm_cnn`` and ``siamese_tcn`` checkpoint formats are supported.

* :func:`score_sequence` — normalise raw timing / movement feature arrays
  with stored scaler statistics, run a forward pass, and return a scored
  result dict suitable for consumption by :class:`BiometricAgent`.

Integration note
----------------
These helpers are intentionally decoupled from the data pipeline.  The caller
is responsible for supplying pre-extracted timing and movement arrays; internal
data-loading code is not imported here.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Union

import numpy as np
import torch

from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationModelConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.bilstm_cnn_model import MouseAuthenticationModel
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel

_logger = logging.getLogger(__name__)

# Module-level in-process cache: resolved absolute path str -> _CheckpointArtifact
_CHECKPOINT_CACHE: dict[str, "_CheckpointArtifact"] = {}

_AnyModel = Union[MouseAuthenticationModel, SiameseTCNModel]


class _CheckpointArtifact:
    """Holds a loaded mouse-authentication model together with its
    normalisation statistics and decision threshold.

    Supports both ``bilstm_cnn`` and ``siamese_tcn`` checkpoint formats.
    For ``siamese_tcn`` checkpoints :attr:`reference_embedding` is set to the
    per-user genuine-mean embedding stored during training.
    """

    __slots__ = (
        "model",
        "model_type",
        "timing_mean",
        "timing_std",
        "movement_mean",
        "movement_std",
        "feature_config",
        "target_user_id",
        "eer_threshold",
        "reference_embedding",
    )

    def __init__(
        self,
        *,
        model: _AnyModel,
        model_type: str,
        timing_mean: np.ndarray,
        timing_std: np.ndarray,
        movement_mean: np.ndarray,
        movement_std: np.ndarray,
        feature_config: MouseSequenceFeatureConfig,
        target_user_id: str,
        eer_threshold: float,
        reference_embedding: np.ndarray | None = None,
    ) -> None:
        self.model = model
        self.model_type = model_type
        self.timing_mean = timing_mean
        self.timing_std = timing_std
        self.movement_mean = movement_mean
        self.movement_std = movement_std
        self.feature_config = feature_config
        self.target_user_id = target_user_id
        self.eer_threshold = eer_threshold
        self.reference_embedding = reference_embedding


def load_checkpoint(checkpoint_path: Path) -> _CheckpointArtifact:
    """Load and cache a mouse-authentication checkpoint from *checkpoint_path*.

    Supports both ``bilstm_cnn`` (original) and ``siamese_tcn`` checkpoint
    formats.  The checkpoint format is detected from the ``model_type`` key
    stored inside the file (absent keys default to ``bilstm_cnn`` for
    backward compatibility with pre-existing checkpoints).

    The result is cached in process memory keyed by the resolved absolute path,
    so subsequent calls with the same path are instant.

    Raises:
        FileNotFoundError: if the ``.pt`` file does not exist at *checkpoint_path*.
    """
    cache_key = str(checkpoint_path.resolve())
    if cache_key in _CHECKPOINT_CACHE:
        return _CHECKPOINT_CACHE[cache_key]

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Biometric checkpoint not found: {checkpoint_path}")

    _logger.info("Loading biometric checkpoint: %s", checkpoint_path)
    # weights_only=False is required because checkpoints contain numpy arrays
    # and Python dataclass dicts alongside the model state dict.
    raw: dict[str, Any] = torch.load(  # noqa: S614
        checkpoint_path, map_location="cpu", weights_only=False
    )

    model_type: str = raw.get("model_type", "bilstm_cnn")
    feature_cfg_dict: dict[str, Any] = raw["feature_config"]
    feature_config = MouseSequenceFeatureConfig(
        timing_features=tuple(feature_cfg_dict["timing_features"]),
        movement_features=tuple(feature_cfg_dict["movement_features"]),
        max_sequence_length=int(feature_cfg_dict["max_sequence_length"]),
        min_sequence_length=int(feature_cfg_dict["min_sequence_length"]),
    )

    val_metrics: dict[str, Any] = raw.get("validation_metrics", {})
    training_config: dict[str, Any] = raw.get("training_config", {})
    eer_threshold = float(
        training_config.get("decision_threshold", val_metrics.get("eer_threshold", 0.5))
    )

    if model_type == "siamese_tcn":
        artifact = _load_siamese_checkpoint(
            raw=raw,
            feature_config=feature_config,
            eer_threshold=eer_threshold,
        )
    else:
        artifact = _load_bilstm_cnn_checkpoint(
            raw=raw,
            feature_config=feature_config,
            eer_threshold=eer_threshold,
        )

    _CHECKPOINT_CACHE[cache_key] = artifact
    _logger.info(
        "Checkpoint ready  model_type=%s  user=%s  eer_threshold=%.3f",
        model_type,
        artifact.target_user_id,
        eer_threshold,
    )
    return artifact


def _load_bilstm_cnn_checkpoint(
    raw: dict[str, Any],
    feature_config: MouseSequenceFeatureConfig,
    eer_threshold: float,
) -> _CheckpointArtifact:
    model_cfg_dict: dict[str, Any] = raw["model_config"]
    model_config = MouseAuthenticationModelConfig(
        lstm_hidden_size=int(model_cfg_dict["lstm_hidden_size"]),
        lstm_layers=int(model_cfg_dict["lstm_layers"]),
        cnn_channels=tuple(int(c) for c in model_cfg_dict["cnn_channels"]),
        projection_dim=int(model_cfg_dict["projection_dim"]),
        dropout=float(model_cfg_dict["dropout"]),
    )
    model = MouseAuthenticationModel(
        timing_input_dim=len(feature_config.timing_features),
        movement_input_dim=len(feature_config.movement_features),
        config=model_config,
    )
    model.load_state_dict(raw["model_state_dict"])
    model.eval()
    return _CheckpointArtifact(
        model=model,
        model_type="bilstm_cnn",
        timing_mean=np.asarray(raw["timing_scaler_mean"], dtype=np.float32),
        timing_std=np.asarray(raw["timing_scaler_std"], dtype=np.float32),
        movement_mean=np.asarray(raw["movement_scaler_mean"], dtype=np.float32),
        movement_std=np.asarray(raw["movement_scaler_std"], dtype=np.float32),
        feature_config=feature_config,
        target_user_id=str(raw.get("target_user_id", "")),
        eer_threshold=eer_threshold,
        reference_embedding=None,
    )


def _load_siamese_checkpoint(
    raw: dict[str, Any],
    feature_config: MouseSequenceFeatureConfig,
    eer_threshold: float,
) -> _CheckpointArtifact:
    siamese_cfg_dict: dict[str, Any] = raw["siamese_model_config"]
    siamese_config = SiameseTCNModelConfig(
        tcn_channels=tuple(int(c) for c in siamese_cfg_dict["tcn_channels"]),
        kernel_size=int(siamese_cfg_dict["kernel_size"]),
        embed_dim=int(siamese_cfg_dict["embed_dim"]),
        dropout=float(siamese_cfg_dict["dropout"]),
        contrastive_margin=float(siamese_cfg_dict["contrastive_margin"]),
    )
    input_dim = len(feature_config.timing_features) + len(feature_config.movement_features)
    model = SiameseTCNModel(input_dim=input_dim, config=siamese_config)
    model.load_state_dict(raw["model_state_dict"])
    model.eval()
    reference_embedding = np.asarray(raw["reference_embedding"], dtype=np.float32)
    return _CheckpointArtifact(
        model=model,
        model_type="siamese_tcn",
        timing_mean=np.asarray(raw["timing_scaler_mean"], dtype=np.float32),
        timing_std=np.asarray(raw["timing_scaler_std"], dtype=np.float32),
        movement_mean=np.asarray(raw["movement_scaler_mean"], dtype=np.float32),
        movement_std=np.asarray(raw["movement_scaler_std"], dtype=np.float32),
        feature_config=feature_config,
        target_user_id=str(raw.get("target_user_id", "")),
        eer_threshold=eer_threshold,
        reference_embedding=reference_embedding,
    )


def score_sequence(
    artifact: _CheckpointArtifact,
    timing_sequence: list[list[float]],
    movement_sequence: list[list[float]],
    length: int | None = None,
) -> dict[str, float]:
    """Run inference for a single session against a loaded *artifact*.

    Dispatches to the appropriate scoring implementation based on the checkpoint
    ``model_type`` (``bilstm_cnn`` or ``siamese_tcn``).

    The raw feature arrays are Z-score normalised using the scaler statistics
    stored in the checkpoint before the forward pass.

    Args:
        artifact: Loaded checkpoint produced by :func:`load_checkpoint`.
        timing_sequence: ``[T, n_timing_features]`` list-of-lists (raw, un-normalised).
        movement_sequence: ``[T, n_movement_features]`` list-of-lists (raw, un-normalised).
        length: Effective sequence length; defaults to ``len(timing_sequence)``.

    Returns:
        Dict with keys:

        * ``score`` — model score (Siamese uses mapped cosine similarity, not a calibrated probability).
        * ``risk`` — ``1 - score``.
        * ``confidence`` — absolute distance from the EER decision threshold.
        * ``eer_threshold`` — stored per-user EER threshold from training.
    """
    if not timing_sequence or not movement_sequence:
        return {
            "score": 0.5,
            "risk": 0.5,
            "confidence": 0.0,
            "eer_threshold": artifact.eer_threshold,
        }

    if artifact.model_type == "siamese_tcn":
        return _score_siamese(artifact, timing_sequence, movement_sequence, length)
    return _score_bilstm_cnn(artifact, timing_sequence, movement_sequence, length)


def _score_bilstm_cnn(
    artifact: _CheckpointArtifact,
    timing_sequence: list[list[float]],
    movement_sequence: list[list[float]],
    length: int | None,
) -> dict[str, float]:
    """Score a session using the BiLSTM+CNN model."""
    max_len = artifact.feature_config.max_sequence_length
    seq_len = length if length is not None else len(timing_sequence)

    timing_arr = np.array(timing_sequence[:max_len], dtype=np.float32)
    movement_arr = np.array(movement_sequence[:max_len], dtype=np.float32)
    effective_len = min(seq_len, max_len)

    safe_timing_std = np.where(artifact.timing_std > 0, artifact.timing_std, 1.0)
    safe_movement_std = np.where(artifact.movement_std > 0, artifact.movement_std, 1.0)
    timing_arr = (timing_arr - artifact.timing_mean) / safe_timing_std
    movement_arr = (movement_arr - artifact.movement_mean) / safe_movement_std

    # Pad to max_sequence_length so LSTM pack_padded_sequence is well-formed
    pad_len = max_len - timing_arr.shape[0]
    if pad_len > 0:
        timing_arr = np.pad(timing_arr, ((0, pad_len), (0, 0)))
        movement_arr = np.pad(movement_arr, ((0, pad_len), (0, 0)))

    timing_tensor = torch.from_numpy(timing_arr).unsqueeze(0)      # (1, T, F_t)
    movement_tensor = torch.from_numpy(movement_arr).unsqueeze(0)  # (1, T, F_m)
    length_tensor = torch.tensor([effective_len], dtype=torch.int64)

    with torch.inference_mode():
        logit = artifact.model(timing_tensor, movement_tensor, length_tensor)

    probability = float(torch.sigmoid(logit).squeeze().item())
    confidence = abs(probability - artifact.eer_threshold)
    return {
        "score": round(probability, 4),
        "risk": round(1.0 - probability, 4),
        "confidence": round(confidence, 4),
        "eer_threshold": round(artifact.eer_threshold, 4),
    }


def _score_siamese(
    artifact: _CheckpointArtifact,
    timing_sequence: list[list[float]],
    movement_sequence: list[list[float]],
    length: int | None,
) -> dict[str, float]:
    """Score a session using the Siamese TCN model.

    The session embedding is compared against the per-user reference embedding
    via cosine similarity, which is then mapped to a [0, 1] score.
    """
    if artifact.reference_embedding is None:
        _logger.warning(
            "Siamese checkpoint for user '%s' has no reference_embedding; "
            "returning neutral score",
            artifact.target_user_id,
        )
        return {
            "score": 0.5,
            "risk": 0.5,
            "confidence": 0.0,
            "eer_threshold": artifact.eer_threshold,
        }

    max_len = artifact.feature_config.max_sequence_length
    seq_len = length if length is not None else len(timing_sequence)

    timing_arr = np.array(timing_sequence[:max_len], dtype=np.float32)
    movement_arr = np.array(movement_sequence[:max_len], dtype=np.float32)
    effective_len = min(seq_len, max_len)

    # Z-score normalise timing and movement separately
    safe_timing_std = np.where(artifact.timing_std > 0, artifact.timing_std, 1.0)
    safe_movement_std = np.where(artifact.movement_std > 0, artifact.movement_std, 1.0)
    timing_arr = (timing_arr - artifact.timing_mean) / safe_timing_std
    movement_arr = (movement_arr - artifact.movement_mean) / safe_movement_std

    # Concatenate to single feature vector per timestep: (T, timing_dim + movement_dim)
    combined_arr = np.concatenate([timing_arr, movement_arr], axis=-1)

    # Pad to max_sequence_length
    pad_len = max_len - combined_arr.shape[0]
    if pad_len > 0:
        combined_arr = np.pad(combined_arr, ((0, pad_len), (0, 0)))

    seq_tensor = torch.from_numpy(combined_arr).unsqueeze(0)        # (1, T, F)
    length_tensor = torch.tensor([effective_len], dtype=torch.int64)

    with torch.inference_mode():
        embedding = artifact.model.encode(seq_tensor, length_tensor)  # type: ignore[attr-defined]

    embedding_np = embedding.squeeze(0).cpu().numpy()  # (D,)
    # Cosine similarity in [-1, 1] → map to probability in [0, 1]
    cosine_sim = float(np.dot(embedding_np, artifact.reference_embedding))
    probability = (cosine_sim + 1.0) / 2.0
    probability = max(0.0, min(1.0, probability))
    confidence = abs(probability - artifact.eer_threshold)
    return {
        "score": probability,
        "risk": round(1.0 - probability, 4),
        "confidence": round(confidence, 4),
        "eer_threshold": artifact.eer_threshold,
    }
