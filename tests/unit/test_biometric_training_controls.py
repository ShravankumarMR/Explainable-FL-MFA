from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from app.agents.biometric.mouse_authentication.bilstm_cnn_trainer import EpochMetrics
from app.agents.biometric.mouse_authentication import bilstm_cnn_train, siamese_tcn_train
from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationTrainingConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.data import (
    FeatureScaler,
    MouseAuthenticationDataset,
    _build_subject_disjoint_indices,
)
from app.agents.biometric.mouse_authentication.inference import _CheckpointArtifact, score_sequence
from app.agents.biometric.mouse_authentication.metrics import (
    compute_classification_metrics,
    compute_operating_point_metrics,
)
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import (
    SiamesePairDataset,
    SiameseDataBundle,
    SiameseTCNTrainer,
    _select_decision_threshold,
)
from app.agents.federated_learning.biometric.fl_client import (
    FederatedBiometricClient,
    PairWeightedCosineEmbeddingLoss,
)


@pytest.mark.parametrize(
    ("module", "loader_name"),
    [
        (bilstm_cnn_train, "create_mouse_authentication_dataloaders"),
        (siamese_tcn_train, "create_siamese_dataloaders"),
    ],
)
@pytest.mark.parametrize("fraction", [None, 0.2])
def test_standalone_cli_passes_heldout_split_to_loader(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    loader_name: str,
    fraction: float | None,
) -> None:
    class LoaderReached(Exception):
        pass

    def capture_loader(**kwargs: object) -> None:
        assert kwargs["heldout_validation_fraction"] == fraction
        raise LoaderReached

    monkeypatch.setattr(module, "_list_available_users", lambda *args, **kwargs: ["target"])
    monkeypatch.setattr(module, loader_name, capture_loader)
    argv = ["--all-users", "--events-path", "unused.csv"]
    if fraction is not None:
        argv.extend(["--heldout-validation-fraction", str(fraction)])

    with pytest.raises(LoaderReached):
        module.main(argv)


def test_dataset_keeps_raw_event_count_separate_from_truncated_sequence_length() -> None:
    dataset = MouseAuthenticationDataset(
        timing_sequences=np.zeros((1, 256, 2), dtype=np.float32),
        movement_sequences=np.zeros((1, 256, 2), dtype=np.float32),
        lengths=np.array([256]),
        labels=np.array([1.0]),
        event_counts=np.array([16_901]),
    )

    sample = dataset[0]

    assert int(sample["length"]) == 256
    assert int(sample["event_count"]) == 16_901


def test_heldout_validation_split_separates_target_sessions_and_impostor_identities() -> None:
    labels = np.array(
        [1, 1, 0, 0, 0, 0, *([1] * 8), *([0] * 2), *([0] * 10)],
        dtype=np.float32,
    )
    user_ids = np.array(
        [
            "target",
            "target",
            "impostor-a",
            "impostor-b",
            "impostor-c",
            "impostor-d",
            *("target" for _ in range(10)),
            *("impostor-a" for _ in range(3)),
            *("impostor-b" for _ in range(2)),
            *("impostor-c" for _ in range(3)),
            *("impostor-d" for _ in range(2)),
        ],
        dtype=object,
    )
    splits = np.array(["training"] * 6 + ["test"] * 20, dtype=object)

    train_indices, validation_indices, test_indices = _build_subject_disjoint_indices(
        labels=labels,
        user_ids=user_ids,
        splits=splits,
        target_user_id="target",
        validation_fraction=0.2,
        random_seed=42,
        heldout_validation_fraction=0.2,
    )

    assert np.array_equal(train_indices, np.arange(6))
    assert set(labels[validation_indices]) == {0.0, 1.0}
    assert set(labels[test_indices]) == {0.0, 1.0}
    assert not set(validation_indices).intersection(test_indices)
    assert np.array_equal(
        np.sort(np.concatenate((validation_indices, test_indices))),
        np.arange(6, len(labels)),
    )
    validation_impostors = set(
        user_ids[validation_indices][
            (labels[validation_indices] == 0.0) & (user_ids[validation_indices] != "target")
        ]
    )
    test_impostors = set(
        user_ids[test_indices][
            (labels[test_indices] == 0.0) & (user_ids[test_indices] != "target")
        ]
    )
    assert not (validation_impostors & test_impostors)
    training_impostors = set(user_ids[train_indices][labels[train_indices] == 0.0])
    assert validation_impostors | test_impostors <= training_impostors
    target_test_indices = np.arange(6, 16)
    assert len(set(validation_indices) | set(test_indices)) == len(
        np.concatenate((validation_indices, test_indices))
    )
    assert set(validation_indices) | set(test_indices) >= set(target_test_indices)


def test_subject_disjoint_test_does_not_duplicate_target_illegal_sessions() -> None:
    labels = np.array([1, 1, 0, 0, 1, 0, 0], dtype=np.float32)
    user_ids = np.array(
        ["target", "target", "impostor-a", "impostor-b", "target", "target", "unseen"],
        dtype=object,
    )
    splits = np.array(
        ["training", "training", "training", "training", "test", "test", "test"],
        dtype=object,
    )

    _, _, test_indices = _build_subject_disjoint_indices(
        labels=labels,
        user_ids=user_ids,
        splits=splits,
        target_user_id="target",
        validation_fraction=0.2,
        random_seed=42,
    )

    assert set(test_indices) == {4, 5, 6}
    assert len(test_indices) == len(np.unique(test_indices))


def test_siamese_trainer_stops_on_validation_patience_and_restores_best_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    trainer = SiameseTCNTrainer(
        model=SiameseTCNModel(
            1, SiameseTCNModelConfig(tcn_channels=(2,), embed_dim=2)
        ),
        config=MouseAuthenticationTrainingConfig(
            epochs=20,
            early_stopping_patience=3,
            early_stopping_min_delta=1e-3,
            device="cpu",
        ),
    )
    validation_eers = iter([0.4, 0.2, 0.21, 0.22, 0.23])
    epoch_count = 0
    references: list[float] = []

    def train_epoch(_: object) -> EpochMetrics:
        nonlocal epoch_count
        epoch_count += 1
        with torch.no_grad():
            trainer.model.encoder._projection.weight.fill_(float(epoch_count))
        return EpochMetrics(0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)

    def validate_epoch(_: object, reference: np.ndarray) -> EpochMetrics:
        references.append(float(reference[0]))
        eer = next(validation_eers)
        return EpochMetrics(0.5, 0.5, 0.5, 0.5, 0.5, eer, 0.5)

    monkeypatch.setattr(trainer, "_train_epoch", train_epoch)
    monkeypatch.setattr(trainer, "_validate_epoch", validate_epoch)
    monkeypatch.setattr(
        trainer,
        "compute_reference_embedding",
        lambda *_: np.array(
            [trainer.model.encoder._projection.weight[0, 0].item()], dtype=np.float32
        ),
    )
    bundle = SimpleNamespace(
        pair_train_loader=SimpleNamespace(dataset=None),
        session_val_loader=None,
        train_sequences=np.zeros((1, 2, 2), dtype=np.float32),
        train_lengths=np.array([2]),
        train_labels=np.array([1.0]),
    )

    history = trainer.fit(bundle)

    assert len(history["train"]) == 5
    assert trainer.training_diagnostics == {
        "epochs_run": 5,
        "best_epoch": 2,
        "best_validation_eer": 0.2,
        "early_stopped": True,
        "stop_reason": "validation_eer_patience_exhausted",
    }
    assert references == [1, 2, 3, 4, 5]
    assert trainer.reference_embedding.tolist() == [2]
    assert torch.all(trainer.model.encoder._projection.weight == 2.0)


def test_siamese_pairs_refresh_without_self_pairs_or_losing_poisoned_labels() -> None:
    def make_dataset() -> SiamesePairDataset:
        return SiamesePairDataset(
            np.zeros((6, 2, 1), dtype=np.float32),
            np.zeros((6, 2, 1), dtype=np.float32),
            np.full(6, 2),
            np.array([1, 1, 1, 0, 0, 0], dtype=np.float32),
            random_seed=42,
        )

    dataset = make_dataset()
    initial = dataset._pair_a.copy(), dataset._pair_b.copy()
    original_labels = dataset._pair_labels.copy()
    dataset._pair_labels[0] *= -1
    poisoned_labels = dataset._pair_labels.copy()
    dataset.resample()
    assert np.array_equal(dataset._pair_labels, poisoned_labels)
    assert np.all(dataset._pair_a[original_labels == 1] != dataset._pair_b[original_labels == 1])
    assert not (np.array_equal(initial[0], dataset._pair_a) and np.array_equal(initial[1], dataset._pair_b))

    repeat = make_dataset()
    repeat.resample()
    assert np.array_equal(repeat._pair_a, dataset._pair_a)
    assert np.array_equal(repeat._pair_b, dataset._pair_b)


def test_siamese_uses_configured_contrastive_margin() -> None:
    trainer = SiameseTCNTrainer(
        SiameseTCNModel(1, SiameseTCNModelConfig(tcn_channels=(2,), contrastive_margin=0.6))
    )
    assert isinstance(trainer._criterion, torch.nn.CosineEmbeddingLoss)
    assert trainer._criterion.margin == 0.6

    client = SimpleNamespace(
        model_type="siamese_tcn",
        fl_loss="weighted_bce",
        siamese_config=SiameseTCNModelConfig(contrastive_margin=0.6),
    )
    bundle = SimpleNamespace(
        pair_train_loader=SimpleNamespace(
            dataset=SimpleNamespace(_pair_labels=np.array([1.0, -1.0]))
        )
    )
    FederatedBiometricClient._configure_fl_loss(client, trainer=trainer, data_bundle=bundle)
    assert isinstance(trainer._criterion, PairWeightedCosineEmbeddingLoss)
    assert trainer._criterion.base.margin == 0.6


def test_siamese_threshold_search_checks_all_distinct_scores() -> None:
    labels = np.array([0] * 301 + [1], dtype=np.float32)
    scores = np.concatenate(
        [np.linspace(0.1, 0.91, 300, dtype=np.float32), [0.99, 0.910001]]
    ).astype(np.float32)
    threshold = _select_decision_threshold(labels, scores, default=0.5)
    assert threshold == float(scores[-1])
    assert compute_classification_metrics(labels, scores, decision_threshold=threshold)[3] == pytest.approx(2 / 3)


def test_siamese_far_calibration_maximizes_recall_and_handles_ties() -> None:
    labels = np.array([0, 1, 1, 0, 1], dtype=np.float32)
    scores = np.array([0.99, 0.98, 0.9, 0.8, 0.7], dtype=np.float32)
    threshold = _select_decision_threshold(labels, scores, default=0.5, max_far=0.5)
    operating = compute_operating_point_metrics(labels, scores, threshold=threshold)
    assert operating.far == 0.5
    assert operating.frr == pytest.approx(1 / 3)

    tied_labels = np.array([0, 1], dtype=np.float32)
    tied_scores = np.array([1, 1], dtype=np.float32)
    reject_all = _select_decision_threshold(tied_labels, tied_scores, default=0.5, max_far=0)
    operating = compute_operating_point_metrics(tied_labels, tied_scores, threshold=reject_all)
    assert reject_all > 1
    assert operating.far == 0
    assert operating.frr == 1
    with pytest.raises(ValueError, match="both validation classes"):
        _select_decision_threshold(np.array([1]), np.array([0.5]), default=0.5, max_far=0)


def test_siamese_inference_preserves_far_threshold_precision() -> None:
    model = SiameseTCNModel(2, SiameseTCNModelConfig(tcn_channels=(2,), embed_dim=2))
    model.eval()
    threshold = float(np.nextafter(np.float32(1), np.float32(np.inf)))
    artifact = _CheckpointArtifact(
        model=model,
        model_type="siamese_tcn",
        timing_mean=np.zeros(1, dtype=np.float32),
        timing_std=np.ones(1, dtype=np.float32),
        movement_mean=np.zeros(1, dtype=np.float32),
        movement_std=np.ones(1, dtype=np.float32),
        feature_config=MouseSequenceFeatureConfig(max_sequence_length=8),
        target_user_id="target",
        eer_threshold=threshold,
        reference_embedding=np.array([1, 0], dtype=np.float32),
    )
    result = score_sequence(artifact, [[0.0]] * 8, [[0.0]] * 8)
    assert result["eer_threshold"] == threshold
    assert result["score"] < result["eer_threshold"]


@pytest.mark.parametrize("skip_test_evaluation", [True, False])
def test_siamese_run_saves_calibration_and_optional_test_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, skip_test_evaluation: bool
) -> None:
    rng = np.random.default_rng(42)
    sequences = rng.normal(size=(8, 8, 2)).astype(np.float32)
    lengths = np.full(8, 8)
    labels = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float32)
    pair_dataset = SiamesePairDataset(
        sequences[:, :, :1], sequences[:, :, 1:], lengths, labels, num_pairs=16
    )
    sessions = MouseAuthenticationDataset(
        sequences[:, :, :1], sequences[:, :, 1:], lengths, labels
    )
    scaler = FeatureScaler(np.zeros(1, dtype=np.float32), np.ones(1, dtype=np.float32))
    bundle = SiameseDataBundle(
        pair_train_loader=DataLoader(pair_dataset, batch_size=8),
        session_val_loader=DataLoader(sessions, batch_size=8),
        session_test_loader=DataLoader(sessions, batch_size=8),
        train_sequences=sequences,
        train_lengths=lengths,
        train_labels=labels,
        train_size=8,
        validation_size=8,
        test_size=8,
        timing_scaler=scaler,
        movement_scaler=scaler,
    )
    model_config = SiameseTCNModelConfig(tcn_channels=(2,), embed_dim=2, dropout=0)
    training_config = MouseAuthenticationTrainingConfig(
        epochs=2, batch_size=8, device="cpu", max_validation_far=0
    )
    trainer = SiameseTCNTrainer(SiameseTCNModel(2, model_config), training_config)

    def reject_test_call(**_: object) -> None:
        raise AssertionError("Validation-only run must not score the test set")

    if skip_test_evaluation:
        monkeypatch.setattr(siamese_tcn_train.SiameseLocalClient, "local_test", reject_test_call)
    history, validation, test, analysis = siamese_tcn_train._train_and_evaluate_siamese(
        trainer, bundle, skip_test_evaluation=skip_test_evaluation
    )
    assert (test is None) == skip_test_evaluation
    assert analysis["validation_operating_point"]["far"] == 0
    if not skip_test_evaluation:
        assert analysis["operating_points"]["decision_threshold"]["threshold"] == trainer.decision_threshold
    output = tmp_path / "model.pt"
    metrics_path = tmp_path / "model_metrics.json"
    siamese_tcn_train._save_siamese_checkpoint(
        output_path=output,
        metrics_path=metrics_path,
        trainer=trainer,
        feature_config=MouseSequenceFeatureConfig(
            timing_features=("dt",), movement_features=("x",), max_sequence_length=8
        ),
        siamese_config=model_config,
        training_config=replace(training_config, decision_threshold=trainer.decision_threshold),
        bank_name="global",
        target_user_id="target",
        events_path=tmp_path / "events.csv",
        bundle=bundle,
        history=history,
        validation_metrics=validation,
        test_metrics=test,
        biometric_analysis=analysis,
    )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert output.exists()
    assert (metrics["final_test"] is None) == skip_test_evaluation
    assert metrics["biometric_analysis"]["validation_operating_point"]["far"] == 0
    assert metrics["training_config"]["decision_threshold"] == trainer.decision_threshold
    assert metrics["training_diagnostics"]["best_epoch"] in (1, 2)


def test_siamese_cli_forwards_fixed_split_seed(monkeypatch: pytest.MonkeyPatch) -> None:
    class LoaderReached(Exception):
        pass

    def capture_loader(**kwargs: object) -> None:
        assert kwargs["random_seed"] == 7
        assert kwargs["split_seed"] == 42
        raise LoaderReached

    monkeypatch.setattr(siamese_tcn_train, "_list_available_users", lambda *args, **kwargs: ["target"])
    monkeypatch.setattr(siamese_tcn_train, "create_siamese_dataloaders", capture_loader)
    with pytest.raises(LoaderReached):
        siamese_tcn_train.main([
            "--all-users", "--events-path", "unused.csv", "--random-seed", "7",
            "--split-seed", "42", "--skip-test-evaluation", "--max-validation-far", "0.01",
        ])

    with pytest.raises(SystemExit):
        siamese_tcn_train._parse_args(["--max-validation-far", "1.1"])
