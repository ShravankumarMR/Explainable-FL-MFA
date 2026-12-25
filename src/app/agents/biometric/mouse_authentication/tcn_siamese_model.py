"""Siamese Temporal Convolutional Network for mouse-dynamics authentication.

Architecture
------------
A single shared :class:`TCNEncoder` maps each session to an L2-normalised
embedding vector.  The encoder stacks dilated residual Conv1d blocks with
exponentially increasing dilation rates (1, 2, 4, …) followed by masked mean
pooling and a linear projection.

During training pairs of sessions are processed and
``nn.CosineEmbeddingLoss`` is applied (positive pair → label 1, negative pair
→ label −1).  During inference a session embedding is compared against a
per-user reference embedding (mean of enrolled genuine sessions) that is stored
inside the checkpoint.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from app.agents.biometric.mouse_authentication.config import SiameseTCNModelConfig


class _ResidualBlock(nn.Module):
    """Dilated Conv1d residual block used inside :class:`TCNEncoder`."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self._conv_net = nn.Sequential(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                dilation=dilation,
                padding="same",
            ),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size,
                dilation=dilation,
                padding="same",
            ),
            nn.BatchNorm1d(out_channels),
        )
        self._downsample = (
            nn.Conv1d(in_channels, out_channels, kernel_size=1)
            if in_channels != out_channels
            else None
        )
        self._relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self._downsample is None else self._downsample(x)
        return self._relu(self._conv_net(x) + residual)


def _masked_mean(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Compute mean over the valid (non-padded) time steps.

    Args:
        x: Feature tensor of shape ``(B, C, T)``.
        lengths: Valid sequence lengths of shape ``(B,)``.

    Returns:
        Mean-pooled tensor of shape ``(B, C)``.
    """
    T = x.shape[-1]
    mask = (
        (torch.arange(T, device=x.device)[None, :] < lengths[:, None])
        .unsqueeze(1)
        .to(x.dtype)
    )
    return (x * mask).sum(dim=-1) / lengths.clamp(min=1).unsqueeze(1).to(x.dtype)


class TCNEncoder(nn.Module):
    """Stacked dilated residual TCN that maps ``(B, T, F) → (B, embed_dim)``.

    Args:
        input_dim: Number of input features per timestep.
        config: Model hyperparameters.
    """

    def __init__(self, input_dim: int, config: SiameseTCNModelConfig) -> None:
        super().__init__()
        if not config.tcn_channels:
            raise ValueError("tcn_channels must contain at least one channel")
        blocks: list[nn.Module] = []
        in_ch = input_dim
        for i, out_ch in enumerate(config.tcn_channels):
            dilation = 2**i
            blocks.append(
                _ResidualBlock(in_ch, out_ch, config.kernel_size, dilation, config.dropout)
            )
            in_ch = out_ch
        self._blocks = nn.Sequential(*blocks)
        self._projection = nn.Linear(in_ch, config.embed_dim)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        out = self._blocks(x.transpose(1, 2))  # (B, C, T)
        pooled = _masked_mean(out, lengths)     # (B, C)
        return self._projection(pooled)         # (B, embed_dim)


class SiameseTCNModel(nn.Module):
    """Siamese mouse-authentication model backed by a shared :class:`TCNEncoder`.

    The model processes the **concatenated** timing and movement feature vectors
    ``[timing | movement]`` of shape ``(B, T, timing_dim + movement_dim)``.

    Typical usage
    -------------
    *Training*::

        emb_a, emb_b = model(seq_a, len_a, seq_b, len_b)
        loss = nn.CosineEmbeddingLoss()(emb_a, emb_b, pair_labels)  # ±1

    *Inference*::

        emb = model.encode(seq, lengths)              # (1, D)
        score = float((emb @ reference_embedding).squeeze())  # cosine sim
        probability = (score + 1.0) / 2.0             # map [-1,1] → [0,1]
    """

    def __init__(
        self,
        input_dim: int,
        config: SiameseTCNModelConfig | None = None,
    ) -> None:
        super().__init__()
        self._config = config or SiameseTCNModelConfig()
        self._encoder = TCNEncoder(input_dim, self._config)

    @property
    def embed_dim(self) -> int:
        """Dimensionality of the output embedding."""
        return self._config.embed_dim

    @property
    def contrastive_margin(self) -> float:
        return self._config.contrastive_margin

    @property
    def encoder(self) -> TCNEncoder:
        return self._encoder

    def encode(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Return the L2-normalised session embedding.

        Args:
            x: Session features of shape ``(B, T, input_dim)``.
            lengths: Valid sequence lengths of shape ``(B,)``.

        Returns:
            Unit-norm embedding tensor of shape ``(B, embed_dim)``.
        """
        embeddings = self._encoder(x, lengths)
        norms = torch.linalg.norm(embeddings, dim=-1, keepdim=True)
        safe_norms = norms.clamp_min(torch.finfo(embeddings.dtype).eps)
        return embeddings / safe_norms

    def forward(
        self,
        x1: torch.Tensor,
        lengths1: torch.Tensor,
        x2: torch.Tensor,
        lengths2: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a pair of sessions.

        Returns:
            ``(embed1, embed2)`` — both L2-normalised, ready for
            ``nn.CosineEmbeddingLoss``.
        """
        return self.encode(x1, lengths1), self.encode(x2, lengths2)
