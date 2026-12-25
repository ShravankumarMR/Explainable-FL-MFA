from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import torch

from app.agents.biometric.mouse_authentication.config import SiameseTCNModelConfig
from app.agents.biometric.mouse_authentication.metrics import compute_equal_error_rate
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.federated_learning.biometric.security import clip_updates, detect_anomalous_update
from app.agents.federated_learning.biometric.secure_aggregation import (
    add_noise,
    secure_aggregate,
)


def test_siamese_metrics_handle_nan_probability_scores() -> None:
    eer, threshold = compute_equal_error_rate(np.array([0.0, 1.0]), np.array([np.nan, 0.9]))

    assert np.isfinite(eer)
    assert np.isfinite(threshold)
    assert 0.0 <= eer <= 1.0


def test_siamese_tcn_encode_avoids_nan_for_zero_norm_embeddings() -> None:
    model = SiameseTCNModel(
        input_dim=2,
        config=SiameseTCNModelConfig(
            tcn_channels=(4,),
            kernel_size=3,
            embed_dim=3,
            dropout=0.0,
        ),
    )
    x = torch.zeros((2, 5, 2), dtype=torch.float32)
    lengths = torch.full((2,), 5, dtype=torch.int64)

    embeddings = model.encode(x, lengths)

    assert torch.isfinite(embeddings).all()
    assert torch.allclose(torch.linalg.norm(embeddings, dim=-1), torch.ones((2,), dtype=torch.float32), atol=1e-6)


def test_detect_anomalous_update_uses_relative_deviation() -> None:
    global_weights = {"w": torch.tensor([3.0, 4.0])}  # norm = 5
    local_weights = {"w": torch.tensor([6.0, 8.0])}   # update norm = 5

    report = detect_anomalous_update(
        global_weights,
        local_weights,
        max_update_norm=10.0,
        max_deviation_norm=0.5,
    )

    assert report["update_norm"] == 5.0
    assert report["global_norm"] == 5.0
    assert report["deviation_norm"] == 1.0
    assert report["is_anomalous"] is True


def test_clip_updates_scales_by_global_l2_norm() -> None:
    update = {"w": torch.tensor([6.0, 8.0])}  # norm = 10
    clipped = clip_updates(update, max_norm=5.0)

    assert torch.allclose(clipped["w"], torch.tensor([3.0, 4.0]))


def test_secure_noise_preserves_integer_state_buffers() -> None:
    weights = {
        "running_mean": torch.tensor([1.0, 2.0]),
        "running_var": torch.tensor([0.25, 0.5]),
        "num_batches_tracked": torch.tensor(4, dtype=torch.long),
    }

    noisy = add_noise(weights, sigma=1.0, seed=42)

    assert noisy["num_batches_tracked"].item() == 4
    assert torch.equal(noisy["running_var"], weights["running_var"])
    assert noisy["running_mean"].dtype == torch.float32


def test_secure_aggregation_keeps_batch_norm_variances_non_negative() -> None:
    aggregated, diagnostics = secure_aggregate(
        [{"layer.running_var": torch.tensor([-0.2, 0.4])}],
        [1],
        mode="none",
    )

    assert torch.all(aggregated["layer.running_var"] >= 1e-6)
    assert diagnostics["batch_norm_variance_values_clamped"] == 1.0


def test_update_clipping_excludes_batch_norm_buffers_and_clips_parameter_deltas() -> None:
    global_weights = {
        "weight": torch.tensor([100.0, 100.0]),
        "layer.running_var": torch.tensor([2.0]),
        "layer.num_batches_tracked": torch.tensor(1000, dtype=torch.long),
    }
    clients: list[Mapping[str, torch.Tensor]] = [
        {
            "weight": torch.tensor([103.0, 104.0]),
            "layer.running_var": torch.tensor([4.0]),
            "layer.num_batches_tracked": torch.tensor(1001, dtype=torch.long),
        },
        {
            "weight": torch.tensor([100.0, 100.0]),
            "layer.running_var": torch.tensor([2.0]),
            "layer.num_batches_tracked": torch.tensor(1003, dtype=torch.long),
        },
    ]

    aggregated, diagnostics = secure_aggregate(
        clients, [1, 1], mode="update_clip_noise", max_norm=1.0, sigma=0.0,
        global_weights=global_weights, parameter_names={"weight"},
    )

    assert torch.allclose(aggregated["weight"], torch.tensor([100.3, 100.4]))
    assert torch.equal(aggregated["layer.running_var"], torch.tensor([3.0]))
    assert aggregated["layer.num_batches_tracked"].item() == 1002
    assert aggregated["layer.num_batches_tracked"].dtype == torch.long
    assert diagnostics["clipped_client_count"] == 1


def test_update_clipping_requires_global_state_and_parameter_names() -> None:
    import pytest

    with pytest.raises(ValueError, match="global weights"):
        secure_aggregate([{"weight": torch.tensor([1.0])}], [1], mode="update_clip_noise")
