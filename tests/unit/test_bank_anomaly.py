from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from app.agents.biometric.mouse_authentication.data import (
    FeatureScaler,
    MouseAuthenticationDataBundle,
    MouseAuthenticationDataset,
)
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import SiameseDataBundle
from app.agents.federated_learning.biometric.anomaly import (
    IndependentAnomalyArtifact,
    fit_bank_anomaly,
    fit_independent_anomaly_model,
    fit_independent_anomaly_threshold,
    save_independent_anomaly_artifact,
    score_bank_anomaly,
)
from app.agents.federated_learning.biometric.novelty_experiment import (
    NoveltyExperimentConfig,
    build_novelty_manifest,
    write_novelty_summary,
)


def _dataset(impostor_value: float) -> MouseAuthenticationDataset:
    timing = np.ones((4, 5, 1), dtype=np.float32)
    movement = np.ones((4, 5, 1), dtype=np.float32)
    timing[2:] = impostor_value
    movement[2:] = impostor_value
    return MouseAuthenticationDataset(
        timing, movement, np.array([5, 4, 5, 4]), np.array([1, 1, 0, 0])
    )


@pytest.mark.parametrize("architecture", ["bilstm", "siamese"])
def test_bank_anomaly_uses_only_genuine_sessions_and_stays_local(
    tmp_path: Path, architecture: str
) -> None:
    scaler = FeatureScaler(np.zeros(1), np.ones(1))

    def bundle(impostor_value: float) -> MouseAuthenticationDataBundle | SiameseDataBundle:
        train = _dataset(impostor_value)
        validation = _dataset(impostor_value)
        loader = DataLoader(validation, batch_size=2)
        if architecture == "bilstm":
            return MouseAuthenticationDataBundle(
                DataLoader(train, batch_size=2), loader, loader, 4, 4, 4, scaler, scaler
            )
        return SiameseDataBundle(
            pair_train_loader=DataLoader(train, batch_size=2),
            session_val_loader=loader,
            session_test_loader=loader,
            train_sequences=torch.cat(
                (train._timing_sequences, train._movement_sequences), dim=-1
            ).numpy(),
            train_lengths=train._lengths.numpy(),
            train_labels=train._labels.numpy(),
            train_size=4,
            validation_size=4,
            test_size=4,
            timing_scaler=scaler,
            movement_scaler=scaler,
        )

    first = tmp_path / "first" / "bank_a" / "anomaly.pt"
    second = tmp_path / "second" / "bank_b" / "anomaly.pt"
    model_a, threshold_a = fit_bank_anomaly(
        bundle(10), output_path=first, random_seed=7, epochs=1, hidden_dim=3
    )
    model_b, threshold_b = fit_bank_anomaly(
        bundle(100), output_path=second, random_seed=7, epochs=1, hidden_dim=3
    )
    assert threshold_a == threshold_b
    for key, tensor in model_a.state_dict().items():
        torch.testing.assert_close(tensor, model_b.state_dict()[key])
    saved = torch.load(first, weights_only=True)
    assert saved["threshold"]["training_sample_count"] == 2
    assert saved["threshold"]["validation_sample_count"] == 2
    assert score_bank_anomaly(model_a, _dataset(10)).shape == (4,)
    with pytest.raises(FileExistsError):
        fit_bank_anomaly(bundle(10), output_path=first, random_seed=7, epochs=1)
    with pytest.raises(ValueError, match="bank directory"):
        fit_bank_anomaly(bundle(10), output_path=tmp_path / "global" / "anomaly.pt", random_seed=7)


def test_anomaly_threshold_never_uses_training_scores_to_calibrate() -> None:
    threshold = fit_independent_anomaly_threshold(np.array([999.0]), np.zeros(3))
    assert threshold["threshold"] == 1e-6


def test_invalid_sequence_lengths_and_epochs_are_rejected() -> None:
    sequences = torch.ones(2, 4, 2)
    with pytest.raises(ValueError, match="lengths"):
        fit_independent_anomaly_model(sequences, torch.tensor([4, 0]), sequences, torch.tensor([4, 4]))
    with pytest.raises(ValueError, match="epochs"):
        fit_independent_anomaly_model(
            sequences, torch.tensor([4, 4]), sequences, torch.tensor([4, 4]), epochs=0
        )


def test_public_summary_rejects_bank_private_metrics(tmp_path: Path) -> None:
    config = NoveltyExperimentConfig(
        architecture="siamese_tcn",
        model_seeds=(42,),
        split_seeds=(42,),
        personalisation_conditions=("global",),
    )
    assert build_novelty_manifest(config)["status"] == "planned"
    with pytest.raises(ValueError, match="private metrics"):
        write_novelty_summary(
            tmp_path / "summary.json",
            config=config,
            seed_metrics=[{"global": {"threshold": 0.5}}],
        )
    assert not (tmp_path / "summary.json").exists()


def test_json_anomaly_artifact_cannot_be_saved_globally(tmp_path: Path) -> None:
    artifact = IndependentAnomalyArtifact(0.5, {"threshold": 0.5}, {})
    with pytest.raises(ValueError, match="bank directory"):
        save_independent_anomaly_artifact(tmp_path / "global" / "anomaly.json", artifact)
    assert not (tmp_path / "global" / "anomaly.json").exists()
