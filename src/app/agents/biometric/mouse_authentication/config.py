from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class MouseSequenceFeatureConfig:
    timing_features: tuple[str, ...] = (
        "dt",
        "button_event",
        "drag_event",
        "pressed_event",
        "released_event",
    )
    movement_features: tuple[str, ...] = (
        "x",
        "y",
        "dx",
        "dy",
        "distance",
        "speed",
    )
    max_sequence_length: int = 256
    min_sequence_length: int = 8

    @property
    def all_features(self) -> tuple[str, ...]:
        return self.timing_features + self.movement_features


@dataclass(frozen=True)
class MouseAuthenticationModelConfig:
    lstm_hidden_size: int = 64
    lstm_layers: int = 2
    cnn_channels: tuple[int, ...] = (32, 64)
    projection_dim: int = 64
    dropout: float = 0.2


@dataclass(frozen=True)
class SiameseTCNModelConfig:
    """Configuration for the Siamese TCN alternative model.

    The TCN encoder processes the concatenated timing+movement feature vector
    (``timing_dim + movement_dim`` channels) through a stack of dilated residual
    blocks with exponentially increasing dilation rates (1, 2, 4, …).

    Attributes:
        tcn_channels: Output channel counts for each residual block.  The
            dilation of block *i* is ``2**i``.
        kernel_size: Convolution kernel width (applied with ``padding='same'``).
        embed_dim: Dimensionality of the final L2-normalised session embedding.
        dropout: Dropout probability applied inside each residual block.
        contrastive_margin: Margin used in ``nn.CosineEmbeddingLoss``.
    """

    tcn_channels: tuple[int, ...] = (64, 128, 128)
    kernel_size: int = 3
    embed_dim: int = 64
    dropout: float = 0.2
    contrastive_margin: float = 0.2


@dataclass(frozen=True)
class MouseAuthenticationTrainingConfig:
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 25
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 1e-3
    validation_fraction: float = 0.2
    heldout_validation_fraction: float | None = None
    random_seed: int = 42
    decision_threshold: float = 0.5
    device: str | None = None
    max_validation_far: float | None = None
    split_seed: int | None = None


@dataclass(frozen=True)
class FederatedBankConfig:
    """Centralized bank-aware configuration for mouse authentication workflows."""

    BANK_NAME: str = "global"
    BANK_DATA_DIR: str | None = None
    BANK_OUTPUT_DIR: str | None = None

    def resolved_data_dir(self, project_root: Path) -> Path:
        if self.BANK_DATA_DIR:
            return Path(self.BANK_DATA_DIR).resolve()
        if self.BANK_NAME == "global":
            return (project_root / "data" / "processed" / "mouse_dynamics").resolve()
        return (
            project_root
            / "data"
            / "processed"
            / "mouse_dynamics"
            / "federated_data"
            / self.BANK_NAME
        ).resolve()

    def resolved_output_dir(self, project_root: Path) -> Path:
        if self.BANK_OUTPUT_DIR:
            return Path(self.BANK_OUTPUT_DIR).resolve()
        return (project_root / "outputs" / self.BANK_NAME).resolve()