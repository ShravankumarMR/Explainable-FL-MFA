from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from app.agents.biometric.mouse_authentication.data import (
    MouseAuthenticationDataBundle,
    MouseAuthenticationDataset,
)
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import SiameseDataBundle


@dataclass(frozen=True)
class IndependentAnomalyArtifact:
    threshold: float
    threshold_payload: dict[str, Any]
    model_state_dict: dict[str, torch.Tensor]


class TemporalSequenceAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32) -> None:
        super().__init__()
        if input_dim < 1 or hidden_dim < 1:
            raise ValueError("input_dim and hidden_dim must be positive")
        self.encoder = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.decoder = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, input_dim)

    def forward(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if sequences.ndim != 3:
            raise ValueError("sequences must have shape [batch, time, features]")
        if lengths.shape != (sequences.shape[0],):
            raise ValueError("lengths must have shape [batch]")
        packed = nn.utils.rnn.pack_padded_sequence(
            sequences,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.encoder(packed)
        repeated = hidden.squeeze(0).unsqueeze(1).repeat(1, sequences.shape[1], 1)
        decoded, _ = self.decoder(repeated)
        return self.output(decoded)


def _validate_sequences(sequences: torch.Tensor, lengths: torch.Tensor) -> None:
    if sequences.ndim != 3 or any(size == 0 for size in sequences.shape):
        raise ValueError("sequences must have non-empty [batch, time, feature] dimensions")
    if lengths.shape != (sequences.shape[0],):
        raise ValueError("lengths must match the sequence batch")
    if not torch.isfinite(sequences).all():
        raise ValueError("sequences must contain finite values")
    if torch.any(lengths < 1) or torch.any(lengths > sequences.shape[1]):
        raise ValueError("lengths must be between 1 and the sequence length")


def _masked_reconstruction_error(
    model: TemporalSequenceAutoencoder,
    sequences: torch.Tensor,
    lengths: torch.Tensor,
) -> np.ndarray:
    _validate_sequences(sequences, lengths)
    model.eval()
    batches: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(sequences), 32):
            batch = sequences[start : start + 32]
            batch_lengths = lengths[start : start + 32]
            reconstructed = model(batch, batch_lengths)
            squared_error = (reconstructed - batch).pow(2)
            mask = torch.arange(batch.shape[1], device=batch.device)[None, :]
            mask = mask < batch_lengths[:, None]
            per_time = squared_error.mean(dim=-1)
            scores = (per_time * mask).sum(dim=-1) / batch_lengths.to(per_time.dtype)
            batches.append(scores.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(batches)


def fit_independent_anomaly_model(
    genuine_sequences: torch.Tensor,
    genuine_lengths: torch.Tensor,
    validation_sequences: torch.Tensor,
    validation_lengths: torch.Tensor,
    *,
    random_seed: int = 42,
    epochs: int = 20,
    learning_rate: float = 1e-3,
    hidden_dim: int = 32,
    device: str | torch.device = "cpu",
) -> IndependentAnomalyArtifact:
    sequences = torch.as_tensor(genuine_sequences, dtype=torch.float32, device=device)
    lengths = torch.as_tensor(genuine_lengths, dtype=torch.int64, device=device)
    validation = torch.as_tensor(validation_sequences, dtype=torch.float32, device=device)
    validation_lengths = torch.as_tensor(validation_lengths, dtype=torch.int64, device=device)
    _validate_sequences(sequences, lengths)
    _validate_sequences(validation, validation_lengths)
    if validation.shape[-1] != sequences.shape[-1]:
        raise ValueError("genuine and validation feature dimensions must match")
    if epochs < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("epochs and learning_rate must be positive")

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(random_seed)
        model = TemporalSequenceAutoencoder(sequences.shape[-1], hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    model.train()
    for _ in range(epochs):
        for start in range(0, len(sequences), 32):
            batch = sequences[start : start + 32]
            batch_lengths = lengths[start : start + 32]
            optimizer.zero_grad(set_to_none=True)
            reconstructed = model(batch, batch_lengths)
            mask = torch.arange(batch.shape[1], device=device)[None, :] < batch_lengths[:, None]
            loss = ((reconstructed - batch).pow(2).mean(dim=-1) * mask).sum()
            loss = loss / batch_lengths.to(loss.dtype).sum()
            if not torch.isfinite(loss):
                raise FloatingPointError("Independent anomaly training produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()

    training_scores = _masked_reconstruction_error(model, sequences, lengths)
    validation_scores = _masked_reconstruction_error(model, validation, validation_lengths)
    threshold_payload = fit_independent_anomaly_threshold(
        training_scores,
        validation_scores,
    )
    threshold = float(threshold_payload["threshold"])
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    return IndependentAnomalyArtifact(
        threshold=threshold,
        threshold_payload=threshold_payload,
        model_state_dict=state,
    )


def fit_independent_anomaly_threshold(
    genuine_training_scores: np.ndarray,
    genuine_validation_scores: np.ndarray,
) -> dict[str, float | int | str]:
    training = np.asarray(genuine_training_scores, dtype=np.float64).reshape(-1)
    validation = np.asarray(genuine_validation_scores, dtype=np.float64).reshape(-1)
    if training.size == 0 or validation.size == 0:
        raise ValueError("Training and validation genuine anomaly scores are required")
    if not np.isfinite(training).all() or not np.isfinite(validation).all():
        raise ValueError("Anomaly scores must contain only finite values")
    if np.any(training < 0.0) or np.any(validation < 0.0):
        raise ValueError("Anomaly scores must be non-negative")

    median = float(np.median(validation))
    mad = float(np.median(np.abs(validation - median)))
    robust_sigma = 1.4826 * mad
    threshold = median + 3.0 * robust_sigma
    if threshold <= median:
        threshold = float(np.quantile(validation, 0.95))
    if threshold <= 0.0:
        threshold = 1e-6
    return {
        "method": "validation_genuine_mad_v1",
        "threshold": float(threshold),
        "validation_median": median,
        "validation_mad": mad,
        "training_sample_count": int(training.size),
        "validation_sample_count": int(validation.size),
    }


def load_independent_anomaly_model(
    input_dim: int,
    state_dict: dict[str, torch.Tensor],
    *,
    hidden_dim: int = 32,
) -> TemporalSequenceAutoencoder:
    model = TemporalSequenceAutoencoder(input_dim=input_dim, hidden_dim=hidden_dim)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def score_independent_anomaly(
    model: TemporalSequenceAutoencoder,
    sequences: torch.Tensor,
    lengths: torch.Tensor,
) -> np.ndarray:
    device = next(model.parameters()).device
    scores = _masked_reconstruction_error(
        model,
        torch.as_tensor(sequences, dtype=torch.float32, device=device),
        torch.as_tensor(lengths, dtype=torch.int64, device=device),
    )
    if not np.isfinite(scores).all() or np.any(scores < 0.0):
        raise FloatingPointError("Independent anomaly scores must be finite and non-negative")
    return scores


def _dataset_sequences(dataset: MouseAuthenticationDataset) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(dataset, MouseAuthenticationDataset):
        raise TypeError("Expected a MouseAuthenticationDataset")
    return (
        torch.cat((dataset._timing_sequences, dataset._movement_sequences), dim=-1),
        dataset._lengths,
    )


def fit_bank_anomaly(
    bundle: MouseAuthenticationDataBundle | SiameseDataBundle,
    *,
    output_path: Path,
    random_seed: int,
    epochs: int = 20,
    hidden_dim: int = 32,
) -> tuple[TemporalSequenceAutoencoder, float]:
    """Train and calibrate a separate model using bank-local genuine sessions only."""
    if output_path.parent.name not in {"bank_a", "bank_b"}:
        raise ValueError("Anomaly artifacts must be saved directly under a bank directory")
    if output_path.exists():
        raise FileExistsError(f"Anomaly artifact already exists: {output_path}")
    if isinstance(bundle, SiameseDataBundle):
        train_sequences = torch.as_tensor(bundle.train_sequences, dtype=torch.float32)
        train_lengths = torch.as_tensor(bundle.train_lengths, dtype=torch.int64)
        train_labels = torch.as_tensor(bundle.train_labels)
        validation = bundle.session_val_loader.dataset
    elif isinstance(bundle, MouseAuthenticationDataBundle):
        train = bundle.train_loader.dataset
        if not isinstance(train, MouseAuthenticationDataset):
            raise TypeError("Expected a MouseAuthenticationDataset for training")
        train_sequences, train_lengths = _dataset_sequences(train)
        train_labels = train._labels
        validation = bundle.validation_loader.dataset
    else:
        raise TypeError("Unsupported biometric data bundle")
    if not isinstance(validation, MouseAuthenticationDataset):
        raise TypeError("Expected a MouseAuthenticationDataset for validation")
    genuine_train = train_labels == 1
    genuine_validation = validation._labels == 1
    if not genuine_train.any() or not genuine_validation.any():
        raise ValueError("Genuine training and validation sessions are required")
    validation_sequences, validation_lengths = _dataset_sequences(validation)
    artifact = fit_independent_anomaly_model(
        train_sequences[genuine_train],
        train_lengths[genuine_train],
        validation_sequences[genuine_validation],
        validation_lengths[genuine_validation],
        random_seed=random_seed,
        epochs=epochs,
        hidden_dim=hidden_dim,
    )
    model = load_independent_anomaly_model(
        train_sequences.shape[-1], artifact.model_state_dict, hidden_dim=hidden_dim
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("xb") as file:
        torch.save(
            {
                "model": "temporal_sequence_autoencoder",
                "input_dim": train_sequences.shape[-1],
                "hidden_dim": hidden_dim,
                "random_seed": random_seed,
                "epochs": epochs,
                "preprocessing": {
                    "timing_mean": bundle.timing_scaler.mean.tolist(),
                    "timing_std": bundle.timing_scaler.std.tolist(),
                    "movement_mean": bundle.movement_scaler.mean.tolist(),
                    "movement_std": bundle.movement_scaler.std.tolist(),
                },
                "threshold": artifact.threshold_payload,
                "model_state_dict": artifact.model_state_dict,
            },
            file,
        )
    return model, artifact.threshold


def score_bank_anomaly(
    model: TemporalSequenceAutoencoder, dataset: MouseAuthenticationDataset
) -> np.ndarray:
    sequences, lengths = _dataset_sequences(dataset)
    return score_independent_anomaly(model, sequences, lengths)


def save_independent_anomaly_artifact(
    path: Path,
    artifact: IndependentAnomalyArtifact,
    *,
    hidden_dim: int = 32,
) -> None:
    if path.parent.name not in {"bank_a", "bank_b"}:
        raise ValueError("Anomaly artifacts must be saved directly under a bank directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(artifact.threshold_payload)
    payload["hidden_dim"] = int(hidden_dim)
    payload["model"] = "temporal_sequence_autoencoder"
    payload["model_state_dict"] = {
        key: value.tolist() for key, value in artifact.model_state_dict.items()
    }
    with path.open("x", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
