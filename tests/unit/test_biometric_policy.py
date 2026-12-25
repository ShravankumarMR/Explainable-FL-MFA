from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from app.agents.federated_learning.biometric import policy_experiment
from app.agents.federated_learning.biometric import inference_service
from app.agents.federated_learning.biometric import evaluation
from app.agents.federated_learning.biometric.fedavg_server import save_global_checkpoint
from app.agents.federated_learning.biometric.policy import (
    OVERRIDE_VARIANT,
    PolicyThresholds,
    apply_policy,
    compute_policy_metrics,
    fit_anomaly_threshold,
    fit_quality_event_count_cutoff,
    session_quality_score,
)
from app.agents.federated_learning.biometric.inference_service import (
    _bank_feature_scalers,
    _calibration_enrollment_samples,
    _latest_round as inference_latest_round,
    _model_and_threshold,
    _training_genuine_samples,
)
from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationTrainingConfig,
    MouseAuthenticationModelConfig,
    MouseSequenceFeatureConfig,
    SiameseTCNModelConfig,
)
from app.agents.biometric.mouse_authentication.data import (
    FeatureScaler,
    MouseAuthenticationDataset,
    _build_subject_disjoint_indices,
    apply_feature_scaler,
)
from app.agents.biometric.mouse_authentication.tcn_siamese_model import SiameseTCNModel
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import SiameseTCNTrainer
from app.agents.federated_learning.biometric.thresholding import compute_far_constrained_threshold


@pytest.mark.parametrize("select_round", [inference_latest_round, policy_experiment._latest_round])
def test_latest_round_ignores_stale_directories_after_shorter_run(
    tmp_path: Path, select_round: Callable[[Path], int]
) -> None:
    for round_index in (1, 2, 3, 10):
        (tmp_path / f"round_{round_index}").mkdir()
    (tmp_path / "federated_run_summary.json").write_text(
        json.dumps({"rounds": [{"round": 1}, {"round": 2}, {"round": 3}]}),
        encoding="utf-8",
    )
    assert select_round(tmp_path) == 3


@pytest.mark.parametrize("select_round", [inference_latest_round, policy_experiment._latest_round])
def test_latest_round_rejects_missing_manifest_checkpoint(
    tmp_path: Path, select_round: Callable[[Path], int]
) -> None:
    (tmp_path / "round_10").mkdir()
    (tmp_path / "federated_run_summary.json").write_text(
        json.dumps({"rounds": [{"round": 3}]}), encoding="utf-8"
    )
    with pytest.raises(FileNotFoundError, match="round_3"):
        select_round(tmp_path)


def test_latest_round_supports_legacy_runs_without_a_summary(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / "round_1").mkdir()
    (tmp_path / "round_2").mkdir()
    assert inference_latest_round(tmp_path) == 2
    assert "No run summary" in caplog.text


def test_latest_round_rejects_invalid_summary(tmp_path: Path) -> None:
    (tmp_path / "round_10").mkdir()
    (tmp_path / "federated_run_summary.json").write_text(
        json.dumps({"rounds": []}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="no valid completed rounds"):
        inference_latest_round(tmp_path)


def test_inference_requires_bank_threshold(tmp_path: Path) -> None:
    (tmp_path / "federated_run_summary.json").write_text(
        json.dumps({"rounds": [{"round": 1}]}), encoding="utf-8"
    )
    global_dir = tmp_path / "round_1" / "global"
    global_dir.mkdir(parents=True)
    (global_dir / "model.pt").touch()
    with pytest.raises(FileNotFoundError, match="threshold"):
        _model_and_threshold(
            bank_name="bank_a",
            model_scope="central",
            model_type="siamese_tcn",
            project_root=tmp_path,
            run_root=tmp_path,
        )


def test_three_signal_policy_vetoes_anomaly_and_routes_low_quality_to_review() -> None:
    result = apply_policy(
        np.array([0.95, 0.95, 0.2]),
        np.array([0.1, 0.9, 0.1]),
        np.array([1.0, 1.0, 0.2]),
        thresholds=PolicyThresholds(similarity=0.7, anomaly=0.5, quality=0.5),
        variant="three_signal",
    )

    assert result.actions == ("allow", "trigger_mfa", "manual_review")
    assert result.accepted.tolist() == [True, False, False]


def test_similarity_only_ignores_local_anomaly_and_quality_signals() -> None:
    result = apply_policy(
        np.array([0.9]),
        np.array([100.0]),
        np.array([0.0]),
        thresholds=PolicyThresholds(similarity=0.7, anomaly=0.5, quality=0.5),
        variant="similarity_only",
    )

    assert result.actions == ("allow",)


def test_far_constrained_threshold_and_policy_handle_reject_all() -> None:
    labels = np.array([0, 1], dtype=np.float32)
    scores = np.array([1.0, 1.0], dtype=np.float32)
    threshold = compute_far_constrained_threshold(labels, scores, max_far=0.0)
    assert threshold.threshold > 1.0
    assert threshold.far == 0.0
    assert threshold.frr == 1.0
    assert threshold.source == "validation_far_constraint"
    result = apply_policy(
        scores, np.zeros(2), np.ones(2),
        thresholds=PolicyThresholds(similarity=threshold.threshold, anomaly=1.0),
        variant="similarity_only",
    )
    assert result.actions == ("trigger_mfa", "trigger_mfa")


def test_federated_calibration_persists_training_scalers_and_far_constraint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MouseSequenceFeatureConfig()
    timing = FeatureScaler(np.zeros(5, dtype=np.float32), np.ones(5, dtype=np.float32))
    movement = FeatureScaler(np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32))
    bundle = SimpleNamespace(timing_scaler=timing, movement_scaler=movement)
    monkeypatch.setattr(evaluation, "_build_bilstm_trainer", lambda **_: object())
    monkeypatch.setattr(
        evaluation, "_score_bilstm_split",
        lambda **_: (np.array([0, 1], dtype=np.float32), np.array([1, 1], dtype=np.float32), 0.5),
    )
    calibration = evaluation.calibrate_bank_threshold(
        round_index=1, bank_name="bank_a", model_type="bilstm_cnn", model_weights={},
        feature_config=config, bilstm_config=MouseAuthenticationModelConfig(),
        siamese_config=SiameseTCNModelConfig(),
        training_config=MouseAuthenticationTrainingConfig(max_validation_far=0.0),
        data_bundle=bundle,
    )
    assert calibration.threshold > 1.0
    assert calibration.validation_artifacts.metrics["far"] == 0.0
    assert calibration.payload["source"] == "validation_far_constraint"
    assert calibration.payload["max_validation_far"] == 0.0
    assert calibration.payload["preprocessing"]["timing_features"] == list(config.timing_features)
    assert calibration.payload["preprocessing"]["movement_std"] == movement.std.tolist()
    assert calibration.payload["preprocessing"]["split_seed"] == 42


def test_legacy_or_invalid_scaler_metadata_is_not_silently_accepted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = MouseSequenceFeatureConfig()
    assert _bank_feature_scalers({}, config) is None
    assert "does not match threshold calibration" in caplog.text
    with pytest.raises(ValueError, match="Unsupported"):
        _bank_feature_scalers({"preprocessing": {"method": "unknown"}}, config)
    with pytest.raises(ValueError, match="timing preprocessing"):
        _bank_feature_scalers(
            {"preprocessing": {"method": "bank_training_scaler_v1", "timing_features": ["wrong"]}},
            config,
        )


def test_runtime_scoring_matches_calibration_preprocessing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MouseSequenceFeatureConfig()
    rng = np.random.default_rng(42)
    samples = []
    for index, split in enumerate(("training", "training", "test")):
        timing = rng.normal(size=(12, 5)).astype(np.float32)
        movement = rng.normal(size=(12, 6)).astype(np.float32)
        timing[0, 0] = 50.0
        samples.append(SimpleNamespace(
            user_id="target", session_id=f"s{index}", split=split, label=1,
            timing_sequence=timing, movement_sequence=movement, length=8, event_count=8,
        ))
    timing_scaler = FeatureScaler(np.full(5, 0.3, dtype=np.float32), np.full(5, 0.7, dtype=np.float32))
    movement_scaler = FeatureScaler(np.full(6, -0.5, dtype=np.float32), np.full(6, 1.2, dtype=np.float32))
    payload = {"preprocessing": {
        "method": "bank_training_scaler_v1",
        "timing_features": list(config.timing_features),
        "movement_features": list(config.movement_features),
        "timing_mean": timing_scaler.mean.tolist(), "timing_std": timing_scaler.std.tolist(),
        "movement_mean": movement_scaler.mean.tolist(), "movement_std": movement_scaler.std.tolist(),
        "validation_fraction": 0.2, "heldout_validation_fraction": 0.2, "split_seed": 42,
    }}
    torch.manual_seed(42)
    model = SiameseTCNModel(11, SiameseTCNModelConfig(tcn_channels=(4,), embed_dim=3, dropout=0))
    model.eval()
    timing = np.stack([apply_feature_scaler(s.timing_sequence, s.length, timing_scaler) for s in samples])
    movement = np.stack([apply_feature_scaler(s.movement_sequence, s.length, movement_scaler) for s in samples])
    assert timing[2, 0, 0] == 10.0
    assert not timing[:, 8:].any()
    trainer = SiameseTCNTrainer(model, MouseAuthenticationTrainingConfig(device="cpu"))
    trainer._reference_embedding = trainer.compute_reference_embedding(
        np.concatenate([timing[:2], movement[:2]], axis=-1),
        np.array([8, 8]), np.array([1.0, 1.0]),
    )
    dataset = MouseAuthenticationDataset(timing[2:], movement[2:], np.array([8]), np.array([1.0]))
    _, calibration_scores = trainer.collect_evaluation_outputs(DataLoader(dataset, batch_size=1))
    monkeypatch.setattr(inference_service.pd, "read_csv", lambda _: pd.DataFrame({"user_id": ["target"]}))
    monkeypatch.setattr(inference_service, "_build_session_samples", lambda *_args, **_kwargs: samples)
    monkeypatch.setattr(
        inference_service, "_model_and_threshold",
        lambda **_: (model, 0.5, 1, tmp_path / "model.pt", payload),
    )

    result = inference_service.score_sample(
        bank_name="bank_a", model_scope="central", model_type="siamese_tcn",
        user_id="target", session_id="s2", project_root=tmp_path, run_root=tmp_path,
    )

    assert result["preprocessing"] == "bank_training_scaler_v1"
    assert result["score"] == pytest.approx(float(calibration_scores[0]), abs=1e-7)


def test_strict_runtime_enrollment_excludes_training_validation_sessions() -> None:
    labels = np.array([1, 1, 1, 1, 0, 0, 1, 0], dtype=np.float32)
    users = np.array(["target"] * 4 + ["a", "b", "target", "unseen"], dtype=object)
    splits = np.array(["training"] * 6 + ["test"] * 2, dtype=object)
    train_indices, _, _ = _build_subject_disjoint_indices(
        labels=labels, user_ids=users, splits=splits, target_user_id="target",
        validation_fraction=0.25, random_seed=42,
    )
    samples = [
        SimpleNamespace(label=int(labels[i]), split=splits[i], session_id=f"s{i}")
        for i in range(len(labels)) if users[i] == "target"
    ]
    payload = {"preprocessing": {
        "validation_fraction": 0.25, "heldout_validation_fraction": None, "split_seed": 42,
    }}
    enrollment = _calibration_enrollment_samples(samples, payload)
    assert [s.session_id for s in enrollment] == [
        f"s{i}" for i in train_indices if users[i] == "target"
    ]


def test_policy_evaluation_rejects_changed_calibration_scalers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = MouseSequenceFeatureConfig()
    dataset = MouseAuthenticationDataset(
        np.zeros((1, 8, 5), dtype=np.float32), np.zeros((1, 8, 6), dtype=np.float32),
        np.array([8]), np.array([1.0]),
    )
    bundle = SimpleNamespace(
        session_test_loader=SimpleNamespace(dataset=dataset),
        timing_scaler=FeatureScaler(np.ones(5, dtype=np.float32), np.ones(5, dtype=np.float32)),
        movement_scaler=FeatureScaler(np.zeros(6, dtype=np.float32), np.ones(6, dtype=np.float32)),
    )
    monkeypatch.setattr(policy_experiment, "_client_data_bundle", lambda **_: bundle)
    global_dir = tmp_path / "round_1" / "global"
    bank_dir = tmp_path / "round_1" / "bank_a"
    global_dir.mkdir(parents=True)
    bank_dir.mkdir(parents=True)
    (global_dir / "model.pt").touch()
    (bank_dir / "thresholds.json").write_text(json.dumps({"preprocessing": {
        "method": "bank_training_scaler_v1",
        "timing_features": list(config.timing_features),
        "movement_features": list(config.movement_features),
        "timing_mean": [0.0] * 5, "timing_std": [1.0] * 5,
        "movement_mean": [0.0] * 6, "movement_std": [1.0] * 6,
    }}), encoding="utf-8")
    with pytest.raises(ValueError, match="no longer matches calibration scalers"):
        policy_experiment._score_bank(
            bank_name="bank_a", target_user_id="target", project_root=tmp_path,
            run_root=tmp_path, round_index=1, random_seed=42, quality_threshold=0.75,
            minimum_quality_events=16, run_config={}, override_margin=0.15,
        )


def test_override_ablation_only_bypasses_anomaly_at_high_similarity() -> None:
    result = apply_policy(
        np.array([0.82, 0.95, 0.95]),
        np.array([0.9, 0.9, 0.9]),
        np.array([1.0, 1.0, 0.2]),
        thresholds=PolicyThresholds(
            similarity=0.7,
            anomaly=0.5,
            quality=0.5,
            override_similarity=0.9,
        ),
        variant=OVERRIDE_VARIANT,
    )

    assert result.actions == ("trigger_mfa", "allow", "manual_review")


def test_anomaly_threshold_is_fitted_from_finite_local_genuine_distances() -> None:
    baseline = fit_anomaly_threshold(np.array([0.1, 0.1, 0.2, 0.2]))

    assert baseline["sample_count"] == 4
    assert baseline["threshold"] >= baseline["median"]
    with pytest.raises(ValueError, match="finite"):
        fit_anomaly_threshold(np.array([0.1, np.nan]))


def test_quality_score_reports_short_session_reason() -> None:
    assert session_quality_score(8) == (0.5, ("too_few_events",))
    assert session_quality_score(11) == (0.6875, ("too_few_events",))
    assert session_quality_score(12) == (0.75, ())
    assert session_quality_score(32) == (1.0, ())


def test_quality_event_cutoff_is_fitted_from_validation_counts_only() -> None:
    calibration = fit_quality_event_count_cutoff(
        np.array([100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]),
        target_review_rate=0.1,
    )

    assert calibration["event_count_cutoff"] == 101
    assert calibration["validation_review_count"] == 1
    assert calibration["validation_review_rate"] == pytest.approx(0.1)


def test_quality_event_cutoff_rejects_invalid_validation_inputs() -> None:
    with pytest.raises(ValueError, match="required"):
        fit_quality_event_count_cutoff(np.array([]))
    with pytest.raises(ValueError, match="target_review_rate"):
        fit_quality_event_count_cutoff(np.array([10, 20]), target_review_rate=1.0)
    with pytest.raises(ValueError, match="integers"):
        fit_quality_event_count_cutoff(np.array([10.5, 20.0]))


def test_policy_metrics_include_authentication_operating_point() -> None:
    labels = np.array([1, 1, 0, 0], dtype=np.float64)
    scores = np.array([0.9, 0.8, 0.7, 0.1], dtype=np.float64)
    result = apply_policy(
        scores,
        np.zeros(4),
        np.ones(4),
        thresholds=PolicyThresholds(similarity=0.75, anomaly=1.0),
        variant="similarity_only",
    )

    metrics = compute_policy_metrics(labels, scores, result)

    assert metrics["genuine_count"] == 2
    assert metrics["impostor_count"] == 2
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["far"] == pytest.approx(0.0)
    assert metrics["frr"] == pytest.approx(0.0)
    assert metrics["similarity_eer"] >= 0.0
    assert metrics["outlier_precision"] is None


@pytest.mark.parametrize("bank_name", ["bank_a", "bank_b"])
@pytest.mark.parametrize(("split_seed", "expected_split_seed"), [(None, 42), (99, 99)])
def test_policy_experiment_resolves_only_the_selected_bank_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bank_name: str,
    split_seed: int | None,
    expected_split_seed: int,
) -> None:
    bank_dir = tmp_path / "data" / "processed" / "mouse_dynamics" / "federated_data" / bank_name
    bank_dir.mkdir(parents=True)
    (bank_dir / "mouse_events.csv").write_text("user_id\nsentinel\n", encoding="utf-8")
    captured: dict[str, Path] = {}

    class FakeClient:
        def __init__(self, *, bank_name: str, project_root: Path, **_: object) -> None:
            self.events_path = (
                project_root
                / "data"
                / "processed"
                / "mouse_dynamics"
                / "federated_data"
                / bank_name
                / "mouse_events.csv"
            ).resolve()
            captured["path"] = self.events_path

        def _build_data_bundle(self, *, random_seed: int, split_seed: int | None = None) -> str:
            assert random_seed == 45
            assert split_seed == expected_split_seed
            return self.events_path.parent.name

    monkeypatch.setattr(policy_experiment, "FederatedBiometricClient", FakeClient)

    result = policy_experiment._client_data_bundle(
        bank_name=bank_name,
        target_user_id="local-user",
        project_root=tmp_path,
        run_config={"split_seed": split_seed},
        random_seed=42,
        round_index=3,
    )

    assert result == bank_name
    assert captured["path"] == (bank_dir / "mouse_events.csv").resolve()
    assert captured["path"].parent.name == bank_name


def test_public_metrics_allowlist_excludes_local_data_and_profile_sentinels() -> None:
    private = {
        "session_count": 1,
        "accuracy": 0.5,
        "user_id": "private-user-sentinel",
        "session_id": "private-session-sentinel",
        "raw_session": ["private-raw-sentinel"],
        "profile": {"embedding": ["private-profile-sentinel"]},
    }

    public = policy_experiment._public_metrics(private)
    serialized = json.dumps(public)

    assert "private-user-sentinel" not in serialized
    assert "private-session-sentinel" not in serialized
    assert "private-raw-sentinel" not in serialized
    assert "private-profile-sentinel" not in serialized
    assert set(public) == {"session_count", "accuracy"}


def test_public_bank_result_does_not_export_local_threshold_or_profile() -> None:
    payload = {
        "model_diagnostics": {"batch_norm_variance_values_clamped": 0},
        "thresholds": {
            "anomaly": 0.02,
            "profile": {"embedding": ["private-profile-sentinel"]},
        },
        "quality_review_calibration": {
            "source": "bank_validation_artifact",
            "validation_session_count": 8,
            "validation_review_count": 1,
            "validation_review_rate": 0.125,
            "target_review_rate": 0.1,
        },
        "metrics": {"similarity_only": {"accuracy": 0.5, "user_id": "private-user-sentinel"}},
    }

    serialized = json.dumps(policy_experiment._public_bank_result(payload))

    assert "private-profile-sentinel" not in serialized
    assert "private-user-sentinel" not in serialized
    assert '"anomaly"' not in serialized


def test_global_checkpoint_does_not_write_bank_thresholds(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)

    save_global_checkpoint(
        model=model,
        output_root=tmp_path,
        round_index=1,
        metrics={"round": 1, "global": {"weighted_accuracy": 0.5}},
    )

    global_dir = tmp_path / "round_1" / "global"
    assert (global_dir / "model.pt").is_file()
    assert (global_dir / "metrics.json").is_file()
    assert not (global_dir / "thresholds.json").exists()


def test_local_enrollment_profile_uses_training_genuine_sessions_only() -> None:
    samples = [
        SimpleNamespace(label=1, split="training", session_id="train-genuine"),
        SimpleNamespace(label=1, split="test", session_id="test-genuine"),
        SimpleNamespace(label=0, split="training", session_id="train-impostor"),
    ]

    enrollment = _training_genuine_samples(samples)

    assert [sample.session_id for sample in enrollment] == ["train-genuine"]
