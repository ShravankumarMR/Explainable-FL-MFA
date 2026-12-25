"""Trainer, pair dataset, and data-bundle for the Siamese TCN model.

This module provides:

* :class:`SiamesePairDataset` — generates balanced positive/negative session
  pairs from per-session arrays suitable for contrastive training.
* :class:`SiameseDataBundle` — lightweight container produced by
  :func:`create_siamese_dataloaders`.
* :func:`create_siamese_dataloaders` — builds pair and session data-loaders
  from a processed mouse-events source (CSV / parquet / DataFrame).
* :class:`SiameseTCNTrainer` — trains a :class:`SiameseTCNModel` with
  ``nn.CosineEmbeddingLoss``, selects the best checkpoint by validation EER,
  and computes the per-user reference embedding used at inference time.
"""
from __future__ import annotations

import logging
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationTrainingConfig,
    MouseSequenceFeatureConfig,
)
from app.agents.biometric.mouse_authentication.data import (
    create_mouse_authentication_dataloaders,
    FeatureScaler,
    MouseAuthenticationDataset,
)
from app.agents.biometric.mouse_authentication.metrics import (
    compute_authentication_metrics,
)
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.biometric.mouse_authentication.bilstm_cnn_trainer import (
    EpochMetrics,
    _detect_device,
)

_logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SiameseDataBundle:
    """Container produced by :func:`create_siamese_dataloaders`."""

    pair_train_loader: DataLoader
    session_val_loader: DataLoader
    session_test_loader: DataLoader
    # Raw scaled arrays — kept for reference-embedding computation after training.
    train_sequences: np.ndarray  # (N_train, T, timing_dim + movement_dim)
    train_lengths: np.ndarray    # (N_train,)
    train_labels: np.ndarray     # (N_train,)  1=genuine  0=impostor
    train_size: int
    validation_size: int
    test_size: int
    timing_scaler: FeatureScaler
    movement_scaler: FeatureScaler


class SiamesePairDataset(Dataset):
    """Generates balanced positive/negative session pairs.

    Positive pair (pair_label = **1**): two genuine sessions.
    Negative pair (pair_label = **-1**): one genuine + one impostor session.

    Args:
        timing_sequences: Scaled timing arrays of shape ``(N, T, F_t)``.
        movement_sequences: Scaled movement arrays of shape ``(N, T, F_m)``.
        lengths: Valid sequence lengths of shape ``(N,)``.
        labels: Binary session labels (1 = genuine, 0 = impostor), shape ``(N,)``.
        num_pairs: Total number of pairs to generate (half positive, half
            negative).  Defaults to ``max(len(genuine) * 4, 64)``.
        random_seed: RNG seed for reproducible pair sampling.
    """

    def __init__(
        self,
        timing_sequences: np.ndarray,
        movement_sequences: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        *,
        num_pairs: int | None = None,
        random_seed: int = 42,
    ) -> None:
        genuine_idx = np.where(labels == 1)[0]
        impostor_idx = np.where(labels == 0)[0]
        if len(genuine_idx) < 2:
            raise ValueError("SiamesePairDataset requires at least 2 genuine sessions")
        if len(impostor_idx) == 0:
            raise ValueError("SiamesePairDataset requires at least 1 impostor session")

        self._rng = np.random.default_rng(random_seed)
        half = (num_pairs if num_pairs is not None else max(len(genuine_idx) * 4, 64)) // 2
        if half < 1:
            raise ValueError("num_pairs must be at least 2")
        self._genuine_idx = genuine_idx
        self._impostor_idx = impostor_idx
        pair_labels = np.concatenate(
            [np.ones(half, dtype=np.float32), -np.ones(half, dtype=np.float32)]
        )
        self._pair_labels = pair_labels[self._rng.permutation(len(pair_labels))]
        self._pair_kinds = self._pair_labels.copy()
        self._pair_a = np.empty(len(pair_labels), dtype=np.int64)
        self._pair_b = np.empty(len(pair_labels), dtype=np.int64)
        self.resample()

        self._timing = torch.as_tensor(timing_sequences, dtype=torch.float32)
        self._movement = torch.as_tensor(movement_sequences, dtype=torch.float32)
        self._lengths = torch.as_tensor(lengths, dtype=torch.int64)

    def resample(self) -> None:
        positive = self._pair_kinds == 1
        count = int(positive.sum())
        first = self._rng.integers(len(self._genuine_idx), size=count)
        second = (first + self._rng.integers(1, len(self._genuine_idx), size=count)) % len(
            self._genuine_idx
        )
        self._pair_a[positive] = self._genuine_idx[first]
        self._pair_b[positive] = self._genuine_idx[second]
        negative = ~positive
        count = int(negative.sum())
        self._pair_a[negative] = self._rng.choice(self._genuine_idx, size=count)
        self._pair_b[negative] = self._rng.choice(self._impostor_idx, size=count)

    def __len__(self) -> int:
        return len(self._pair_labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        a, b = int(self._pair_a[index]), int(self._pair_b[index])
        return {
            "timing_a": self._timing[a],
            "movement_a": self._movement[a],
            "length_a": self._lengths[a],
            "timing_b": self._timing[b],
            "movement_b": self._movement[b],
            "length_b": self._lengths[b],
            "pair_label": torch.tensor(self._pair_labels[index]),
        }


def create_siamese_dataloaders(
    events_source: Any,
    target_user_id: str,
    feature_config: MouseSequenceFeatureConfig | None = None,
    *,
    bank_name: str = "global",
    batch_size: int = 32,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
    num_pairs_per_epoch: int | None = None,
    heldout_validation_fraction: float | None = None,
    split_seed: int | None = None,
) -> SiameseDataBundle:
    """Build pair and session data-loaders for Siamese TCN training.

    Args:
        events_source: Path to a CSV/parquet file, or a ``pd.DataFrame``.
        target_user_id: The legitimate user whose sessions get label 1.
        feature_config: Feature and sequence-length settings.
        batch_size: Batch size for all data loaders.
        validation_fraction: Fraction of training sessions held out for validation.
        random_seed: RNG seed for train/validation split and pair sampling.
        num_pairs_per_epoch: Total pairs generated for the training pair
            dataset.  Defaults to ``max(n_genuine_train * 4, 64)``.

    Returns:
        A :class:`SiameseDataBundle` ready for :class:`SiameseTCNTrainer`.
    """
    feature_config = feature_config or MouseSequenceFeatureConfig()
    base_bundle = create_mouse_authentication_dataloaders(
        events_source=events_source,
        target_user_id=target_user_id,
        feature_config=feature_config,
        bank_name=bank_name,
        batch_size=batch_size,
        validation_fraction=validation_fraction,
        random_seed=random_seed,
        heldout_validation_fraction=heldout_validation_fraction,
        split_seed=split_seed,
    )

    train_dataset = base_bundle.train_loader.dataset
    if not isinstance(train_dataset, MouseAuthenticationDataset):
        raise TypeError(
            "Expected MouseAuthenticationDataset for Siamese training bundle construction"
        )

    timing_seqs = train_dataset._timing_sequences.detach().cpu().numpy().astype(np.float32)
    movement_seqs = train_dataset._movement_sequences.detach().cpu().numpy().astype(np.float32)
    lengths = train_dataset._lengths.detach().cpu().numpy().astype(np.int64)
    labels = train_dataset._labels.detach().cpu().numpy().astype(np.float32)

    if labels.sum() == 0 or labels.sum() == len(labels):
        raise ValueError(
            "Siamese train split must contain both genuine and impostor sessions"
        )

    pair_dataset = SiamesePairDataset(
        timing_seqs,
        movement_seqs,
        lengths,
        labels,
        num_pairs=num_pairs_per_epoch,
        random_seed=random_seed,
    )

    # Combined training sequences for reference embedding computation.
    combined = np.concatenate([timing_seqs, movement_seqs], axis=-1)

    return SiameseDataBundle(
        pair_train_loader=DataLoader(pair_dataset, batch_size=batch_size, shuffle=True),
        session_val_loader=base_bundle.validation_loader,
        session_test_loader=base_bundle.test_loader,
        train_sequences=combined,
        train_lengths=lengths,
        train_labels=labels,
        train_size=base_bundle.train_size,
        validation_size=base_bundle.validation_size,
        test_size=base_bundle.test_size,
        timing_scaler=base_bundle.timing_scaler,
        movement_scaler=base_bundle.movement_scaler,
    )


def reference_embedding_from_embeddings(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.ndim != 2 or not len(embeddings):
        raise ValueError("At least one session embedding is required")
    values = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
    reference = np.nan_to_num(values.mean(axis=0), nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(reference))
    if norm > 1e-8:
        reference = reference / norm
    return reference.astype(np.float32)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------


class SiameseTCNTrainer:
    """Trains :class:`SiameseTCNModel` with ``nn.CosineEmbeddingLoss``.

    Training uses session pairs (see :class:`SiamesePairDataset`). Validation
    scores each session against a genuine training-session reference. The best
    model snapshot is selected by **lowest validation EER**.

    After :meth:`fit` the trainer automatically computes the per-user reference
    embedding from the genuine training sessions and exposes it via
    :attr:`reference_embedding`.

    Args:
        model: The :class:`SiameseTCNModel` instance to train.
        config: Training hyper-parameters.  ``decision_threshold`` is used for
            accuracy/precision/recall/F1 on validation; EER threshold governs
            best-model selection.
    """

    def __init__(
        self,
        model: SiameseTCNModel,
        config: MouseAuthenticationTrainingConfig | None = None,
    ) -> None:
        self._config = config or MouseAuthenticationTrainingConfig()
        self._device = torch.device(self._config.device or _detect_device())
        self._model = model.to(self._device)
        self._criterion = nn.CosineEmbeddingLoss(margin=model.contrastive_margin)
        self._optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=self._config.learning_rate,
            weight_decay=self._config.weight_decay,
        )
        self._reference_embedding: np.ndarray | None = None
        self._decision_threshold = float(self._config.decision_threshold)
        if self._config.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive")
        if self._config.early_stopping_min_delta < 0.0:
            raise ValueError("early_stopping_min_delta must be non-negative")
        if self._config.max_validation_far is not None and not (
            0.0 <= self._config.max_validation_far <= 1.0
        ):
            raise ValueError("max_validation_far must be between 0 and 1")
        self.training_diagnostics: dict[str, int | float | bool | str] = {}

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    @property
    def model(self) -> SiameseTCNModel:
        return self._model

    @property
    def reference_embedding(self) -> np.ndarray | None:
        """Per-user reference embedding computed after :meth:`fit`."""
        return self._reference_embedding

    @property
    def decision_threshold(self) -> float:
        return self._decision_threshold

    def fit(self, bundle: SiameseDataBundle) -> dict[str, list[EpochMetrics]]:
        """Train for the configured number of epochs and return history.

        The best model (lowest validation EER) is restored before returning.
        The per-user reference embedding is computed from genuine training
        sessions using the best model and stored in :attr:`reference_embedding`.

        Returns:
            ``{"train": [...], "validation": [...]}`` lists of
            :class:`~app.agents.biometric.mouse_authentication.bilstm_cnn_trainer.EpochMetrics`.
        """
        history: dict[str, list[EpochMetrics]] = {"train": [], "validation": []}
        best_state = deepcopy(self._model.state_dict())
        best_val_eer = float("inf")
        best_epoch = 0
        epochs_without_improvement = 0
        stop_reason = "maximum_epochs_reached"

        for epoch in range(self._config.epochs):
            if epoch > 0 and isinstance(bundle.pair_train_loader.dataset, SiamesePairDataset):
                bundle.pair_train_loader.dataset.resample()
            train_metrics = self._train_epoch(bundle.pair_train_loader)
            reference = self.compute_reference_embedding(
                bundle.train_sequences, bundle.train_lengths, bundle.train_labels
            )
            val_metrics = self._validate_epoch(bundle.session_val_loader, reference)
            if not np.isfinite(val_metrics.eer):
                raise FloatingPointError("Validation EER became non-finite during Siamese training")
            history["train"].append(train_metrics)
            history["validation"].append(val_metrics)
            _logger.debug(
                "Epoch %d/%d  train_loss=%.4f  val_eer=%.4f",
                epoch + 1,
                self._config.epochs,
                train_metrics.loss,
                val_metrics.eer,
            )
            if val_metrics.eer < best_val_eer - self._config.early_stopping_min_delta:
                best_val_eer = val_metrics.eer
                best_state = deepcopy(self._model.state_dict())
                best_epoch = epoch + 1
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= self._config.early_stopping_patience:
                stop_reason = "validation_eer_patience_exhausted"
                break

        self._model.load_state_dict(best_state)
        if best_epoch == 0:
            raise FloatingPointError("No finite validation-EER checkpoint was selected")
        self.training_diagnostics = {
            "epochs_run": len(history["train"]),
            "best_epoch": best_epoch,
            "best_validation_eer": float(best_val_eer),
            "early_stopped": len(history["train"]) < self._config.epochs,
            "stop_reason": stop_reason,
        }
        self._reference_embedding = self.compute_reference_embedding(
            bundle.train_sequences,
            bundle.train_lengths,
            bundle.train_labels,
        )
        return history

    def evaluate(self, session_loader: DataLoader) -> EpochMetrics:
        """Evaluate the current model on a session-level data loader."""
        reference_embedding = self._reference_embedding
        if reference_embedding is None:
            raise RuntimeError("Reference embedding must be computed before evaluation")
        metrics, _, _ = self._score_session_loader(
            session_loader,
            reference_embedding=reference_embedding,
            decision_threshold=self._decision_threshold,
        )
        return metrics

    def calibrate_decision_threshold(self, calibration_loader: DataLoader) -> float:
        if self._reference_embedding is None:
            raise RuntimeError("Reference embedding must be computed before threshold calibration")

        _, labels, scores_01 = self._score_session_loader(
            calibration_loader,
            reference_embedding=self._reference_embedding,
            decision_threshold=self._decision_threshold,
        )
        self._decision_threshold = _select_decision_threshold(
            labels,
            scores_01,
            default=self._decision_threshold,
            max_far=self._config.max_validation_far,
        )
        return self._decision_threshold

    def collect_evaluation_outputs(self, session_loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
        if self._reference_embedding is None:
            raise RuntimeError("Reference embedding must be computed before collecting evaluation outputs")
        _, labels, scores_01 = self._score_session_loader(
            session_loader,
            reference_embedding=self._reference_embedding,
            decision_threshold=self._decision_threshold,
        )
        return labels, scores_01

    def compute_reference_embedding(
        self,
        combined_sequences: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
    ) -> np.ndarray:
        """Compute and return the per-user reference embedding.

        The reference is the L2-normalised mean of all genuine training session
        embeddings produced by the current model weights.

        Args:
            combined_sequences: ``(N, T, timing_dim+movement_dim)`` scaled array.
            lengths: Valid sequence lengths ``(N,)``.
            labels: Binary labels ``(N,)`` — 1 for genuine, 0 for impostor.

        Returns:
            1-D ``float32`` numpy array of length ``embed_dim``.
        """
        genuine_mask = labels == 1
        if not genuine_mask.any():
            raise ValueError("At least one genuine training session is required for the reference")

        genuine_seqs = combined_sequences[genuine_mask]
        genuine_lengths = lengths[genuine_mask]

        self._model.eval()
        embeddings_list: list[np.ndarray] = []
        bs = self._config.batch_size

        with torch.inference_mode():
            for start in range(0, len(genuine_seqs), bs):
                batch_seqs = torch.as_tensor(
                    genuine_seqs[start : start + bs], dtype=torch.float32
                ).to(self._device)
                batch_lens = torch.as_tensor(
                    genuine_lengths[start : start + bs], dtype=torch.int64
                ).to(self._device)
                embs = self._model.encode(batch_seqs, batch_lens)
                embeddings_list.append(embs.cpu().numpy())

        return reference_embedding_from_embeddings(np.concatenate(embeddings_list, axis=0))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _train_epoch(self, pair_loader: DataLoader) -> EpochMetrics:
        self._model.train()
        total_loss = 0.0
        total_pairs = 0
        all_labels: list[np.ndarray] = []
        all_scores: list[np.ndarray] = []

        for batch in pair_loader:
            timing_a = batch["timing_a"].to(self._device)
            movement_a = batch["movement_a"].to(self._device)
            lengths_a = batch["length_a"].to(self._device)
            timing_b = batch["timing_b"].to(self._device)
            movement_b = batch["movement_b"].to(self._device)
            lengths_b = batch["length_b"].to(self._device)
            pair_labels = batch["pair_label"].to(self._device)  # {+1, -1}

            # Concatenate timing + movement for TCN input
            seq_a = torch.cat([timing_a, movement_a], dim=-1)
            seq_b = torch.cat([timing_b, movement_b], dim=-1)

            emb_a, emb_b = self._model(seq_a, lengths_a, seq_b, lengths_b)
            loss = self._criterion(emb_a, emb_b, pair_labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Siamese TCN produced a non-finite loss")

            self._optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._model.parameters(), max_norm=1.0)
            if any(
                parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                for parameter in self._model.parameters()
            ):
                raise FloatingPointError("Siamese TCN produced non-finite gradients")
            self._optimizer.step()

            n = int(pair_labels.shape[0])
            total_loss += float(loss.detach().cpu().item()) * n
            total_pairs += n

            cosine_sim = (emb_a * emb_b).sum(dim=-1).detach().cpu().numpy()
            binary_labels = ((pair_labels.detach().cpu().numpy() + 1.0) / 2.0).astype(
                np.float32
            )
            all_labels.append(binary_labels)
            all_scores.append(((cosine_sim + 1.0) / 2.0).astype(np.float32))

        if total_pairs == 0:
            raise ValueError("Pair data loader produced no batches")

        labels_arr = np.concatenate(all_labels)
        scores_arr = np.concatenate(all_scores)
        metrics = compute_authentication_metrics(
            labels_arr,
            scores_arr,
            decision_threshold=self._decision_threshold,
        )
        return EpochMetrics(
            loss=total_loss / total_pairs,
            accuracy=metrics.accuracy,
            precision=metrics.precision,
            recall=metrics.recall,
            f1=metrics.f1,
            eer=metrics.eer,
            eer_threshold=metrics.eer_threshold,
        )

    def _validate_epoch(
        self, session_loader: DataLoader, reference_embedding: np.ndarray
    ) -> EpochMetrics:
        """Validate against the reference built from genuine training sessions."""
        metrics, _, _ = self._score_session_loader(
            session_loader,
            reference_embedding=reference_embedding,
            decision_threshold=self._decision_threshold,
        )
        return metrics

    def _score_session_loader(
        self,
        session_loader: DataLoader,
        *,
        reference_embedding: np.ndarray,
        decision_threshold: float,
    ) -> tuple[EpochMetrics, np.ndarray, np.ndarray]:
        self._model.eval()
        all_embeddings: list[np.ndarray] = []
        all_labels_list: list[np.ndarray] = []

        with torch.inference_mode():
            for batch in session_loader:
                timing = batch["timing_sequence"].to(self._device)
                movement = batch["movement_sequence"].to(self._device)
                lengths = batch["length"].to(self._device)
                labels_batch = batch["label"].cpu().numpy()

                seq = torch.cat([timing, movement], dim=-1)
                embs = self._model.encode(seq, lengths)
                all_embeddings.append(embs.cpu().numpy())
                all_labels_list.append(labels_batch)

        if not all_embeddings:
            raise ValueError("Validation session loader produced no batches")

        embeddings = np.concatenate(all_embeddings, axis=0)   # (N, D)
        embeddings = np.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
        labels_arr = np.concatenate(all_labels_list).astype(np.float32)  # (N,)

        ref = np.nan_to_num(reference_embedding.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

        # Cosine similarity (embeddings are already unit-normalised)
        scores = np.nan_to_num((embeddings @ ref).astype(np.float32), nan=0.0, posinf=1.0, neginf=-1.0)  # (N,)
        scores_01 = np.clip((scores + 1.0) / 2.0, 0.0, 1.0)  # map [-1,1] → [0,1]

        # Use MSE against binary labels as a proxy validation loss
        val_loss = float(np.mean((scores_01 - labels_arr) ** 2))

        metrics = compute_authentication_metrics(
            labels_arr,
            scores_01,
            decision_threshold=decision_threshold,
        )
        epoch_metrics = EpochMetrics(
            loss=val_loss,
            accuracy=metrics.accuracy,
            precision=metrics.precision,
            recall=metrics.recall,
            f1=metrics.f1,
            eer=metrics.eer,
            eer_threshold=metrics.eer_threshold,
        )
        return epoch_metrics, labels_arr, scores_01


def _select_decision_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    default: float,
    max_far: float | None = None,
) -> float:
    if max_far is not None and not 0.0 <= max_far <= 1.0:
        raise ValueError("max_far must be between 0 and 1")
    if labels.size == 0 or np.unique(labels).size < 2:
        if max_far is not None:
            raise ValueError("FAR-constrained calibration requires both validation classes")
        return default

    scores = np.asarray(probabilities, dtype=np.float32)
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Calibration labels and finite scores must have matching shapes")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    tp = np.cumsum(sorted_labels == 1)[ends]
    fp = ends + 1 - tp
    positives = int(np.sum(labels == 1))
    negatives = len(labels) - positives
    if max_far is not None:
        eligible = np.flatnonzero(fp / negatives <= max_far)
        if eligible.size == 0:
            return float(np.nextafter(sorted_scores[0], np.float32(np.inf)))
        # Sorted thresholds descend; the first maximum-TP point has the fewest false accepts.
        index = eligible[int(np.argmax(tp[eligible]))]
    else:
        f1 = 2.0 * tp / (positives + tp + fp)
        best = np.flatnonzero(f1 == f1.max())
        index = best[int(np.argmax(tp[best]))]
    return float(sorted_scores[ends[index]])
