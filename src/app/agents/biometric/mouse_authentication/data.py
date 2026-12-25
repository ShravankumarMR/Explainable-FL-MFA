from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from app.agents.biometric.mouse_authentication.config import MouseSequenceFeatureConfig


@dataclass(frozen=True)
class FeatureScaler:
    mean: np.ndarray
    std: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        return (values - self.mean) / self.std


@dataclass(frozen=True)
class MouseAuthenticationDataBundle:
    train_loader: DataLoader
    validation_loader: DataLoader
    test_loader: DataLoader
    train_size: int
    validation_size: int
    test_size: int
    timing_scaler: FeatureScaler
    movement_scaler: FeatureScaler


class MouseAuthenticationDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        timing_sequences: np.ndarray,
        movement_sequences: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        event_counts: np.ndarray | None = None,
    ) -> None:
        raw_event_counts = np.asarray(lengths if event_counts is None else event_counts)
        if raw_event_counts.shape != np.asarray(lengths).shape:
            raise ValueError("event_counts must have the same shape as lengths")
        if np.any(raw_event_counts < 0):
            raise ValueError("event_counts must be non-negative")
        if not np.equal(raw_event_counts, np.floor(raw_event_counts)).all():
            raise ValueError("event_counts must be integers")
        self._timing_sequences = torch.as_tensor(timing_sequences, dtype=torch.float32)
        self._movement_sequences = torch.as_tensor(movement_sequences, dtype=torch.float32)
        self._lengths = torch.as_tensor(lengths, dtype=torch.int64)
        self._event_counts = torch.as_tensor(raw_event_counts, dtype=torch.int64)
        self._labels = torch.as_tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return int(self._labels.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "timing_sequence": self._timing_sequences[index],
            "movement_sequence": self._movement_sequences[index],
            "length": self._lengths[index],
            "event_count": self._event_counts[index],
            "label": self._labels[index],
        }


class _SessionSample(NamedTuple):
    split: str
    user_id: str
    session_id: str
    timing_sequence: np.ndarray
    movement_sequence: np.ndarray
    length: int
    event_count: int
    label: int


def load_mouse_events_frame(source: Path | str | pd.DataFrame) -> pd.DataFrame:
    if isinstance(source, pd.DataFrame):
        return source.copy()

    source_path = Path(source)
    suffix = source_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(source_path)
    if suffix == ".parquet":
        return pd.read_parquet(source_path)
    raise ValueError("Mouse events source must be a DataFrame, .csv, or .parquet file")


def create_mouse_authentication_dataloaders(
    events_source: Path | str | pd.DataFrame,
    target_user_id: str,
    feature_config: MouseSequenceFeatureConfig | None = None,
    *,
    bank_name: str = "global",
    batch_size: int = 32,
    validation_fraction: float = 0.2,
    random_seed: int = 42,
    heldout_validation_fraction: float | None = None,
    split_seed: int | None = None,
) -> MouseAuthenticationDataBundle:
    feature_config = feature_config or MouseSequenceFeatureConfig()
    events = load_mouse_events_frame(events_source)
    samples = _build_session_samples(
        events,
        target_user_id=target_user_id,
        feature_config=feature_config,
        bank_name=bank_name,
    )

    if len(samples) < 6:
        raise ValueError("At least six session samples are required to build disjoint train/validation/test loaders")

    timing_sequences = np.stack([sample.timing_sequence for sample in samples])
    movement_sequences = np.stack([sample.movement_sequence for sample in samples])
    lengths = np.asarray([sample.length for sample in samples], dtype=np.int64)
    event_counts = np.asarray([sample.event_count for sample in samples], dtype=np.int64)
    labels = np.asarray([sample.label for sample in samples], dtype=np.float32)
    user_ids = np.asarray([sample.user_id for sample in samples], dtype=object)
    splits = np.asarray([sample.split for sample in samples], dtype=object)

    train_indices, validation_indices, test_indices = _build_subject_disjoint_indices(
        labels=labels,
        user_ids=user_ids,
        splits=splits,
        target_user_id=target_user_id,
        validation_fraction=validation_fraction,
        random_seed=random_seed if split_seed is None else split_seed,
        heldout_validation_fraction=heldout_validation_fraction,
    )

    _ensure_binary_labels("train", labels[train_indices])
    _ensure_binary_labels("validation", labels[validation_indices])
    _ensure_binary_labels("test", labels[test_indices])

    timing_scaler = _fit_feature_scaler(timing_sequences[train_indices], lengths[train_indices])
    movement_scaler = _fit_feature_scaler(movement_sequences[train_indices], lengths[train_indices])

    scaled_timing = timing_sequences.copy()
    scaled_movement = movement_sequences.copy()
    _apply_scaler_in_place(scaled_timing, lengths, timing_scaler)
    _apply_scaler_in_place(scaled_movement, lengths, movement_scaler)

    train_dataset = MouseAuthenticationDataset(
        scaled_timing[train_indices],
        scaled_movement[train_indices],
        lengths[train_indices],
        labels[train_indices],
        event_counts[train_indices],
    )
    validation_dataset = MouseAuthenticationDataset(
        scaled_timing[validation_indices],
        scaled_movement[validation_indices],
        lengths[validation_indices],
        labels[validation_indices],
        event_counts[validation_indices],
    )
    test_dataset = MouseAuthenticationDataset(
        scaled_timing[test_indices],
        scaled_movement[test_indices],
        lengths[test_indices],
        labels[test_indices],
        event_counts[test_indices],
    )

    return MouseAuthenticationDataBundle(
        train_loader=DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
        validation_loader=DataLoader(validation_dataset, batch_size=batch_size, shuffle=False),
        test_loader=DataLoader(test_dataset, batch_size=batch_size, shuffle=False),
        train_size=len(train_dataset),
        validation_size=len(validation_dataset),
        test_size=len(test_dataset),
        timing_scaler=timing_scaler,
        movement_scaler=movement_scaler,
    )


def prepare_mouse_authentication_arrays(
    events: pd.DataFrame,
    *,
    target_user_id: str,
    feature_config: MouseSequenceFeatureConfig | None = None,
    bank_name: str = "global",
    allowed_splits: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    samples = _build_session_samples(
        events,
        target_user_id=target_user_id,
        feature_config=feature_config,
        bank_name=bank_name,
        allowed_splits=allowed_splits,
    )
    if not samples:
        raise ValueError("No session sequences were generated from the supplied mouse events")

    return (
        np.stack([sample.timing_sequence for sample in samples]),
        np.stack([sample.movement_sequence for sample in samples]),
        np.asarray([sample.length for sample in samples], dtype=np.int64),
        np.asarray([sample.label for sample in samples], dtype=np.float32),
    )


def _build_session_samples(
    events: pd.DataFrame,
    *,
    target_user_id: str,
    feature_config: MouseSequenceFeatureConfig | None = None,
    bank_name: str = "global",
    allowed_splits: tuple[str, ...] | None = None,
) -> list[_SessionSample]:
    feature_config = feature_config or MouseSequenceFeatureConfig()
    _validate_required_columns(events, feature_config)

    clean_events = events.copy()
    for column in feature_config.all_features + ("record_timestamp", "is_illegal"):
        if column in clean_events.columns:
            clean_events[column] = pd.to_numeric(clean_events[column], errors="coerce")

    if allowed_splits is not None:
        split_filter = {str(split).strip().lower() for split in allowed_splits}
        clean_events = clean_events[
            clean_events["split"].astype(str).str.lower().isin(split_filter)
        ].copy()
        if clean_events.empty:
            raise ValueError(f"No events left after applying split filter: {sorted(split_filter)}")

    normalized_bank = str(bank_name).strip().lower()
    if normalized_bank != "global":
        if "bank_name" in clean_events.columns:
            clean_events = clean_events[
                clean_events["bank_name"].astype(str).str.lower() == normalized_bank
            ].copy()
        elif "bank_id" in clean_events.columns:
            clean_events = clean_events[
                clean_events["bank_id"].astype(str).str.lower() == normalized_bank
            ].copy()
        if clean_events.empty:
            raise ValueError(
                f"No events available for bank '{normalized_bank}'. "
                "Provide bank-partitioned events or include bank_name/bank_id column."
            )

    samples: list[_SessionSample] = []
    for (split, user_id, session_id), session_frame in clean_events.groupby(
        ["split", "user_id", "session_id"], sort=False
    ):
        ordered_session = session_frame.sort_values("record_timestamp").reset_index(drop=True)
        label = _resolve_session_label(ordered_session, str(user_id), target_user_id)
        if label is None or len(ordered_session) < feature_config.min_sequence_length:
            continue

        timing_values = ordered_session.loc[:, feature_config.timing_features].fillna(0.0).to_numpy(
            dtype=np.float32
        )
        movement_values = ordered_session.loc[:, feature_config.movement_features].fillna(0.0).to_numpy(
            dtype=np.float32
        )
        timing_values = np.nan_to_num(timing_values, nan=0.0, posinf=0.0, neginf=0.0)
        movement_values = np.nan_to_num(movement_values, nan=0.0, posinf=0.0, neginf=0.0)

        padded_timing, length = _resample_or_pad_sequence(
            timing_values,
            max_length=feature_config.max_sequence_length,
        )
        padded_movement, _ = _resample_or_pad_sequence(
            movement_values,
            max_length=feature_config.max_sequence_length,
        )

        samples.append(
            _SessionSample(
                split=str(split).lower(),
                user_id=str(user_id),
                session_id=str(session_id),
                timing_sequence=padded_timing,
                movement_sequence=padded_movement,
                length=length,
                event_count=len(ordered_session),
                label=label,
            )
        )

    return samples


def split_genuine_training_indices(
    indices: np.ndarray, validation_fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    if len(indices) < 2 or not 0.0 < validation_fraction < 1.0:
        raise ValueError("At least two genuine sessions and a valid validation fraction are required")
    permutation = rng.permutation(indices)
    validation_count = min(max(int(np.ceil(len(indices) * validation_fraction)), 1), len(indices) - 1)
    return permutation[validation_count:], permutation[:validation_count]


def _build_subject_disjoint_indices(
    *,
    labels: np.ndarray,
    user_ids: np.ndarray,
    splits: np.ndarray,
    target_user_id: str,
    validation_fraction: float,
    random_seed: int,
    heldout_validation_fraction: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if heldout_validation_fraction is not None:
        return _build_heldout_validation_indices(
            labels=labels,
            user_ids=user_ids,
            splits=splits,
            target_user_id=target_user_id,
            validation_fraction=heldout_validation_fraction,
            random_seed=random_seed,
        )

    training_mask = splits == "training"
    test_mask = splits == "test"
    if not training_mask.any():
        raise ValueError("No training split samples found for subject-disjoint split construction")
    if not test_mask.any():
        raise ValueError("No test split samples found for biometric test evaluation")

    training_indices = np.where(training_mask)[0]
    training_labels = labels[training_indices]
    training_user_ids = user_ids[training_indices]

    genuine_training_indices = training_indices[training_labels == 1.0]
    impostor_training_indices = training_indices[training_labels == 0.0]
    if genuine_training_indices.size < 2:
        raise ValueError("Need at least two genuine training sessions to create train and validation splits")
    if impostor_training_indices.size < 2:
        raise ValueError("Need at least two impostor training sessions to create train and validation splits")

    rng = np.random.default_rng(seed=random_seed)

    genuine_train_indices, genuine_validation_indices = split_genuine_training_indices(
        genuine_training_indices, validation_fraction, rng
    )

    impostor_user_ids = np.unique(training_user_ids[training_labels == 0.0])
    if impostor_user_ids.size < 2:
        raise ValueError("Need at least two impostor users in training split for identity-disjoint validation")

    impostor_user_permutation = rng.permutation(impostor_user_ids)
    impostor_validation_user_count = int(np.ceil(impostor_user_permutation.size * validation_fraction))
    impostor_validation_user_count = min(
        max(impostor_validation_user_count, 1),
        impostor_user_permutation.size - 1,
    )
    validation_impostor_users = set(impostor_user_permutation[:impostor_validation_user_count].tolist())
    train_impostor_users = set(impostor_user_permutation[impostor_validation_user_count:].tolist())

    impostor_train_indices = np.asarray(
        [
            int(index)
            for index in impostor_training_indices
            if user_ids[index] in train_impostor_users
        ],
        dtype=np.int64,
    )
    impostor_validation_indices = np.asarray(
        [
            int(index)
            for index in impostor_training_indices
            if user_ids[index] in validation_impostor_users
        ],
        dtype=np.int64,
    )

    train_indices = np.concatenate((genuine_train_indices, impostor_train_indices))
    validation_indices = np.concatenate((genuine_validation_indices, impostor_validation_indices))

    if train_indices.size == 0 or validation_indices.size == 0:
        raise ValueError("Unable to construct non-empty train and validation splits")

    seen_training_users = train_impostor_users.union(validation_impostor_users)
    test_indices = np.where(test_mask)[0]
    test_user_ids = user_ids[test_indices]
    test_labels = labels[test_indices]

    target_test_indices = test_indices[test_user_ids == target_user_id]
    impostor_test_indices = test_indices[
        (test_labels == 0.0) & (test_user_ids != target_user_id)
    ]
    unseen_impostor_test_indices = np.asarray(
        [
            int(index)
            for index in impostor_test_indices
            if user_ids[index] not in seen_training_users
        ],
        dtype=np.int64,
    )

    if target_test_indices.size == 0:
        raise ValueError("No target-user sessions were found in split=test")
    if unseen_impostor_test_indices.size == 0:
        raise ValueError(
            "No unseen impostor users were found in split=test. "
            "Biometric-grade subject-disjoint testing is not possible with this data arrangement."
        )

    test_indices = np.concatenate((target_test_indices, unseen_impostor_test_indices))
    return (
        np.sort(train_indices.astype(np.int64)),
        np.sort(validation_indices.astype(np.int64)),
        np.sort(test_indices.astype(np.int64)),
    )


def _build_heldout_validation_indices(
    *,
    labels: np.ndarray,
    user_ids: np.ndarray,
    splits: np.ndarray,
    target_user_id: str,
    validation_fraction: float,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("heldout_validation_fraction must be between 0 and 1")

    training_indices = np.where(splits == "training")[0]
    source_test_indices = np.where(splits == "test")[0]
    if training_indices.size == 0 or source_test_indices.size == 0:
        raise ValueError("Both training and source test sessions are required")

    train_labels = labels[training_indices]
    if np.unique(train_labels).size != 2:
        raise ValueError("Training split must contain genuine and impostor sessions")

    target_test_indices = source_test_indices[user_ids[source_test_indices] == target_user_id]
    if target_test_indices.size < 2:
        raise ValueError("At least two target-user source-test sessions are required")

    impostor_test_indices = source_test_indices[
        (labels[source_test_indices] == 0.0)
        & (user_ids[source_test_indices] != target_user_id)
    ]
    impostor_test_users = np.unique(user_ids[impostor_test_indices])
    if impostor_test_users.size < 2:
        raise ValueError(
            "At least two non-target impostor identities are required to split source-test "
            "sessions into validation and final test"
        )

    rng = np.random.default_rng(random_seed)
    validation_target_parts: list[np.ndarray] = []
    final_target_parts: list[np.ndarray] = []
    for label in np.unique(labels[target_test_indices]):
        label_indices = target_test_indices[labels[target_test_indices] == label]
        shuffled = rng.permutation(label_indices)
        if shuffled.size == 1:
            if rng.random() < validation_fraction:
                validation_target_parts.append(shuffled)
            else:
                final_target_parts.append(shuffled)
            continue
        validation_count = min(
            max(int(np.ceil(shuffled.size * validation_fraction)), 1),
            shuffled.size - 1,
        )
        validation_target_parts.append(shuffled[:validation_count])
        final_target_parts.append(shuffled[validation_count:])

    validation_impostor_user_count = min(
        max(int(np.ceil(impostor_test_users.size * validation_fraction)), 1),
        impostor_test_users.size - 1,
    )
    shuffled_impostor_users = rng.permutation(impostor_test_users)
    validation_impostor_users = set(
        shuffled_impostor_users[:validation_impostor_user_count].tolist()
    )
    final_impostor_users = set(
        shuffled_impostor_users[validation_impostor_user_count:].tolist()
    )
    validation_impostor_indices = impostor_test_indices[
        np.isin(user_ids[impostor_test_indices], list(validation_impostor_users))
    ]
    final_impostor_indices = impostor_test_indices[
        np.isin(user_ids[impostor_test_indices], list(final_impostor_users))
    ]

    validation_indices = np.concatenate(
        [*validation_target_parts, validation_impostor_indices]
    ).astype(np.int64)
    final_test_indices = np.concatenate(
        [*final_target_parts, final_impostor_indices]
    ).astype(np.int64)

    if not validation_indices.size or not final_test_indices.size:
        raise ValueError("Held-out validation and final test splits must both be non-empty")
    if np.unique(labels[validation_indices]).size != 2:
        raise ValueError("Held-out validation split must contain both classes")
    if np.unique(labels[final_test_indices]).size != 2:
        raise ValueError("Final held-out test split must contain both classes")
    validation_impostor_users = set(
        user_ids[
            validation_indices[
                (labels[validation_indices] == 0.0)
                & (user_ids[validation_indices] != target_user_id)
            ]
        ].tolist()
    )
    final_impostor_users = set(
        user_ids[
            final_test_indices[
                (labels[final_test_indices] == 0.0)
                & (user_ids[final_test_indices] != target_user_id)
            ]
        ].tolist()
    )
    if validation_impostor_users.intersection(final_impostor_users):
        raise RuntimeError("Impostor identities overlap between held-out validation and test")

    return (
        np.sort(training_indices.astype(np.int64)),
        np.sort(validation_indices),
        np.sort(final_test_indices),
    )


def _ensure_binary_labels(split_name: str, labels: np.ndarray) -> None:
    if labels.size == 0:
        raise ValueError(f"{split_name} split is empty")
    positives = int(np.sum(labels == 1.0))
    negatives = int(np.sum(labels == 0.0))
    if positives == 0 or negatives == 0:
        raise ValueError(
            f"{split_name} split must contain both legitimate and impostor sessions. "
            f"Found positives={positives} negatives={negatives}."
        )


def _validate_required_columns(
    events: pd.DataFrame,
    feature_config: MouseSequenceFeatureConfig,
) -> None:
    required_columns = {
        "split",
        "user_id",
        "session_id",
        "record_timestamp",
        "is_illegal",
        *feature_config.all_features,
    }
    missing_columns = sorted(column for column in required_columns if column not in events.columns)
    if missing_columns:
        raise ValueError(f"Mouse events frame is missing required columns: {missing_columns}")


def _resolve_session_label(
    session_frame: pd.DataFrame,
    user_id: str,
    target_user_id: str,
) -> int | None:
    if user_id != target_user_id:
        return 0

    session_split = str(session_frame["split"].iloc[0]).lower()
    if session_split == "training":
        return 1

    illegal_value = session_frame["is_illegal"].dropna()
    if illegal_value.empty:
        return None
    return int(1 - int(illegal_value.max()))


def _resample_or_pad_sequence(values: np.ndarray, *, max_length: int) -> tuple[np.ndarray, int]:
    sequence_length, feature_count = values.shape
    if sequence_length >= max_length:
        sample_indices = np.linspace(0, sequence_length - 1, num=max_length, dtype=np.int64)
        return values[sample_indices], max_length

    padded = np.zeros((max_length, feature_count), dtype=np.float32)
    padded[:sequence_length] = values
    return padded, sequence_length


def _fit_feature_scaler(values: np.ndarray, lengths: np.ndarray) -> FeatureScaler:
    masks = np.arange(values.shape[1])[None, :] < lengths[:, None]
    valid_rows = values[masks]
    mean = valid_rows.mean(axis=0)
    std = valid_rows.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return FeatureScaler(mean=mean.astype(np.float32), std=std.astype(np.float32))


def _apply_scaler_in_place(values: np.ndarray, lengths: np.ndarray, scaler: FeatureScaler) -> None:
    for index, length in enumerate(lengths):
        values[index] = apply_feature_scaler(values[index], int(length), scaler)


def apply_feature_scaler(values: np.ndarray, length: int, scaler: FeatureScaler) -> np.ndarray:
    if values.ndim != 2 or not 0 <= length <= values.shape[0]:
        raise ValueError("Invalid sequence shape or length for feature scaling")
    scaled = np.zeros_like(values, dtype=np.float32)
    transformed = scaler.transform(values[:length]).astype(np.float32)
    transformed = np.nan_to_num(transformed, nan=0.0, posinf=0.0, neginf=0.0)
    scaled[:length] = np.clip(transformed, -10.0, 10.0)
    return scaled