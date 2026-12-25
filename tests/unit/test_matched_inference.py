from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from app.agents.biometric.mouse_authentication.config import (
    MouseAuthenticationTrainingConfig,
    MouseSequenceFeatureConfig,
)
from app.agents.biometric.mouse_authentication.data import FeatureScaler
from app.agents.federated_learning.biometric import matched_inference as inference


class _TinySiamese(nn.Module):
    seen_means: list[float] = []

    def __init__(self) -> None:
        super().__init__()
        self.shift = nn.Parameter(torch.tensor(0.0))

    def encode(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        mask = torch.arange(sequences.shape[1])[None, :] < lengths[:, None]
        first_channel = sequences[:, :, 0]
        means = (first_channel * mask).sum(dim=1) / lengths
        self.seen_means.extend(means.detach().cpu().tolist())
        values = means + self.shift
        embeddings = torch.stack((values, torch.ones_like(values)), dim=-1)
        return torch.nn.functional.normalize(embeddings, dim=-1)


class _TinyAutoencoder:
    def __init__(self, input_dim: int, hidden_dim: int = 32) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim

    def load_state_dict(self, state: dict, strict: bool = True) -> None:
        assert state and strict

    def eval(self) -> "_TinyAutoencoder":
        return self


def _preprocessing(features: MouseSequenceFeatureConfig) -> dict:
    return {
        "method": "bank_training_scaler_v1",
        "timing_features": list(features.timing_features),
        "movement_features": list(features.movement_features),
        "timing_mean": [0.0] * len(features.timing_features),
        "timing_std": [1.0] * len(features.timing_features),
        "movement_mean": [0.0] * len(features.movement_features),
        "movement_std": [1.0] * len(features.movement_features),
        "validation_fraction": 0.2,
        "heldout_validation_fraction": 0.2,
        "split_seed": 7,
    }


@pytest.fixture
def matched_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    project = tmp_path / "project"
    run_root = tmp_path / "run"
    private_root = tmp_path / "private"
    result_path = tmp_path / "matched.json"
    round_dir = run_root / "round_1"
    bank_dir = round_dir / "bank_a"
    private_bank = private_root / "bank_a"
    (round_dir / "global").mkdir(parents=True)
    bank_dir.mkdir(parents=True)
    private_bank.mkdir(parents=True)

    features = MouseSequenceFeatureConfig()
    training = MouseAuthenticationTrainingConfig(
        random_seed=42,
        split_seed=7,
        heldout_validation_fraction=0.2,
    )
    validation_dataset = SimpleNamespace(
        _event_counts=torch.tensor([8, 20], dtype=torch.int64),
    )
    bundle = SimpleNamespace(
        train_sequences=np.zeros((2, 8, len(features.all_features)), dtype=np.float32),
        train_lengths=np.asarray([8, 8], dtype=np.int64),
        train_labels=np.asarray([1.0, 1.0], dtype=np.float32),
        timing_scaler=FeatureScaler(
            mean=np.zeros(len(features.timing_features), dtype=np.float32),
            std=np.ones(len(features.timing_features), dtype=np.float32),
        ),
        movement_scaler=FeatureScaler(
            mean=np.zeros(len(features.movement_features), dtype=np.float32),
            std=np.ones(len(features.movement_features), dtype=np.float32),
        ),
        session_val_loader=SimpleNamespace(dataset=validation_dataset),
    )
    bundle.train_sequences[:, :, 0] = 0.8
    prep = _preprocessing(features)
    threshold_payload = {
        "bank": "bank_a",
        "round": 1,
        "calibration_split": "validation",
        "decision_threshold": 0.6,
        "preprocessing": prep,
    }
    (bank_dir / "thresholds.json").write_text(json.dumps(threshold_payload), encoding="utf-8")

    config = {
        "model_type": "siamese_tcn",
        "bank_a_target_user_id": "alice",
        "bank_b_target_user_id": "bob",
        "random_seed": 42,
        "split_seed": 7,
        "heldout_validation_fraction": 0.2,
        "validation_fraction": 0.2,
        "quality_review_rate": 0.5,
    }
    summary = {
        "config": config,
        "initialization_type": "random",
        "transfer_learning": {"enabled": False, "initialization_type": "random"},
        "rounds": [{"round": 1, "banks": {"bank_a": {}, "bank_b": {}}}],
    }
    run_root.joinpath("federated_run_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )

    def build_bundle(**kwargs):
        assert kwargs["target_user_id"] == "alice"
        return bundle, training, features

    def make_model(model_type, _features):
        assert model_type == "siamese_tcn" and _features.max_sequence_length == 256
        return _TinySiamese()

    def score_anomaly(model, sequences, lengths):
        assert isinstance(model, _TinyAutoencoder)
        assert lengths.tolist() == [8]
        return np.asarray([0.8 if float(sequences[0, 0, 0]) < 0 else 0.2])

    monkeypatch.setattr(inference, "_build_validation_bundle", build_bundle)
    monkeypatch.setattr(inference, "_make_model", make_model)
    monkeypatch.setattr(inference, "TemporalSequenceAutoencoder", _TinyAutoencoder)
    monkeypatch.setattr(inference, "score_independent_anomaly", score_anomaly)

    source_model = _TinySiamese()
    source_checkpoint = round_dir / "global" / "model.pt"
    torch.save(
        {"round": 1, "model_state_dict": source_model.state_dict()},
        source_checkpoint,
    )
    torch.save(
        {"round": 1, "model_state_dict": {"shift": torch.tensor(1.0)}},
        bank_dir / "model.pt",
    )
    source_hash = hashlib.sha256(source_checkpoint.read_bytes()).hexdigest()

    for condition, shift in (("global", 0.0), ("blend", 0.5), ("finetune", -1.0)):
        calibration = {
            "bank": "bank_a",
            "round": 1,
            "calibration_split": "validation",
            "decision_threshold": 0.6,
            "confidence_calibration": {"method": "identity"},
            "preprocessing": prep,
        }
        torch.save(
            {
                "model_state_dict": {"shift": torch.tensor(shift)},
                "round": 1,
                "model_type": "siamese_tcn",
                "condition": condition,
                "calibration": calibration,
            },
            private_bank / f"{condition}_model.pt",
        )
    torch.save(
        {
            "model": "temporal_sequence_autoencoder",
            "input_dim": len(features.all_features),
            "hidden_dim": 32,
            "model_state_dict": {"weight": torch.tensor(1.0)},
            "preprocessing": {
                "timing_mean": [0.0] * len(features.timing_features),
                "timing_std": [1.0] * len(features.timing_features),
                "movement_mean": [0.0] * len(features.movement_features),
                "movement_std": [1.0] * len(features.movement_features),
            },
            "threshold": {
                "method": "validation_genuine_mad_v1",
                "threshold": 0.5,
            },
        },
        private_bank / "independent_anomaly.pt",
    )
    result = {
        "round": 1,
        "model_type": "siamese_tcn",
        "initialization_type": "random",
        "random_seed": 42,
        "split_seed": 7,
        "evaluation_split": "test",
        "blend_alpha": 0.5,
        "global_checkpoint_sha256": source_hash,
        "banks": {
            bank: {name: {"accuracy": 0.5} for name in ("global", "blend", "finetune")}
            for bank in ("bank_a", "bank_b")
        },
    }
    result_path.write_text(json.dumps(result), encoding="utf-8")

    data_dir = (
        project / "data" / "processed" / "mouse_dynamics" / "federated_data" / "bank_a"
    )
    data_dir.mkdir(parents=True)
    rows = []
    for user_id, session_id, dt in (
        ("alice", "genuine", 0.8),
        ("mallory", "impostor", -0.8),
    ):
        for index in range(8):
            row = {
                "bank_name": "bank_a",
                "split": "test",
                "user_id": user_id,
                "session_id": session_id,
                "record_timestamp": index,
                "is_illegal": 0,
            }
            row.update({name: 0.0 for name in features.all_features})
            row["dt"] = dt
            rows.append(row)
    pd.DataFrame(rows).to_csv(data_dir / "mouse_events.csv", index=False)
    return {
        "project_root": project,
        "run_root": run_root,
        "private_root": private_root,
        "result_path": result_path,
    }


def _score(case: dict, *, sample_user_id: str, session_id: str) -> dict:
    return inference.score_matched_session(
        project_root=case["project_root"],
        run_root=case["run_root"],
        private_root=case["private_root"],
        result_path=case["result_path"],
        bank_name="bank_a",
        target_user_id="alice",
        sample_user_id=sample_user_id,
        session_id=session_id,
        split="test",
        condition="global",
        policy_variant="independent_anomaly",
    )


def test_genuine_impostor_and_policy_switches_use_one_scoring_pass(matched_case):
    _TinySiamese.seen_means.clear()
    genuine = _score(matched_case, sample_user_id="alice", session_id="genuine")
    impostor = _score(matched_case, sample_user_id="mallory", session_id="impostor")

    assert genuine["raw_score"] > impostor["raw_score"]
    assert impostor["action"] == "trigger_mfa"
    assert impostor["reason"] == "independent_anomaly_above_validation_threshold"
    assert impostor["policy_actions"] == {
        "similarity_only": {"action": "allow", "reason": "all_applicable_thresholds_met"},
        "independent_anomaly": {
            "action": "trigger_mfa",
            "reason": "independent_anomaly_above_validation_threshold",
        },
        "independent_three_signal": {
            "action": "manual_review",
            "reason": "quality_below_validation_cutoff",
        },
    }
    assert impostor["quality_cutoff"] == 9
    assert impostor["quality_score"] == pytest.approx(8 / 9)
    assert impostor["event_count"] == 8
    assert impostor["policy_actions"]["independent_three_signal"]["action"] == "manual_review"
    assert impostor["condition_comparison"]["global"]["raw_score"] == impostor["raw_score"]
    assert len({round(value, 6) for value in (
        item["raw_score"] for item in impostor["condition_comparison"].values()
    )}) == 3
    assert any(value == pytest.approx(-0.8) for value in _TinySiamese.seen_means)
    assert any("Legacy" in warning for warning in impostor["warnings"])
    assert impostor["provenance"]["quality_cutoff_source"] == "reconstructed_bank_validation_bundle"


def test_each_condition_uses_its_own_threshold_and_confidence_calibration(matched_case):
    private = matched_case["private_root"] / "bank_a"
    global_path = private / "global_model.pt"
    blend_path = private / "blend_model.pt"
    global_model = torch.load(global_path, weights_only=True)
    blend_model = torch.load(blend_path, weights_only=True)
    global_model["calibration"]["decision_threshold"] = 0.0
    blend_model["calibration"]["decision_threshold"] = 1.0
    blend_model["calibration"]["confidence_calibration"] = {
        "method": "platt_logistic", "coef": 2.0, "intercept": -0.2,
    }
    torch.save(global_model, global_path)
    torch.save(blend_model, blend_path)

    scored = _score(matched_case, sample_user_id="mallory", session_id="impostor")
    global_result = scored["condition_comparison"]["global"]
    blend_result = scored["condition_comparison"]["blend"]
    assert global_result["model_threshold"] == 0.0
    assert global_result["confidence_calibration"] == "identity"
    assert global_result["confidence_score"] == pytest.approx(global_result["raw_score"])
    assert global_result["policy_actions"]["similarity_only"]["action"] == "allow"
    assert blend_result["model_threshold"] == 1.0
    assert blend_result["confidence_calibration"] == "platt_logistic"
    assert blend_result["confidence_score"] == pytest.approx(
        1 / (1 + np.exp(-(2 * blend_result["raw_score"] - 0.2)))
    )
    assert blend_result["policy_actions"]["similarity_only"]["action"] == "trigger_mfa"


def test_missing_and_mixed_private_artifacts_fail_explicitly(matched_case):
    missing = matched_case["private_root"] / "bank_a" / "finetune_model.pt"
    missing.unlink()
    with pytest.raises(FileNotFoundError, match="finetune model artifact"):
        _score(matched_case, sample_user_id="mallory", session_id="impostor")

    torch.save(
        {
            "model_state_dict": {"shift": torch.tensor(0.5)},
            "round": 1,
            "model_type": "siamese_tcn",
            "condition": "blend",
            "calibration": {
                "bank": "bank_a",
                "round": 1,
                "calibration_split": "validation",
                "decision_threshold": 0.6,
                "preprocessing": _preprocessing(MouseSequenceFeatureConfig()),
            },
            "provenance": {"bank": "bank_b"},
        },
        matched_case["private_root"] / "bank_a" / "blend_model.pt",
    )
    with pytest.raises(ValueError, match="provenance mismatch"):
        _score(matched_case, sample_user_id="mallory", session_id="impostor")


def test_result_checkpoint_and_target_bindings_are_required(matched_case):
    with pytest.raises(ValueError, match="does not match the recorded bank_a target"):
        inference.score_matched_session(
            project_root=matched_case["project_root"],
            run_root=matched_case["run_root"],
            private_root=matched_case["private_root"],
            result_path=matched_case["result_path"],
            bank_name="bank_a",
            target_user_id="mallory",
            sample_user_id="mallory",
            session_id="impostor",
            split="test",
            condition="global",
            policy_variant="similarity_only",
        )

    result = json.loads(matched_case["result_path"].read_text(encoding="utf-8"))
    result["global_checkpoint_sha256"] = "0" * 64
    matched_case["result_path"].write_text(json.dumps(result), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint hash"):
        _score(matched_case, sample_user_id="mallory", session_id="impostor")


@pytest.mark.parametrize("condition", ["global", "blend"])
def test_private_models_must_match_source_weights(matched_case, condition):
    path = matched_case["private_root"] / "bank_a" / f"{condition}_model.pt"
    artifact = torch.load(path, weights_only=True)
    artifact["model_state_dict"]["shift"] = torch.tensor(9.0)
    torch.save(artifact, path)
    with pytest.raises(ValueError, match=f"Private {condition} model does not match"):
        _score(matched_case, sample_user_id="mallory", session_id="impostor")


def test_stored_quality_cutoff_must_match_reconstructed_validation_data(matched_case):
    model_path = matched_case["private_root"] / "bank_a" / "global_model.pt"
    artifact = torch.load(model_path, weights_only=True)
    artifact["quality_cutoff"] = {
        "event_count_cutoff": 100,
        "target_review_rate": 0.5,
    }
    torch.save(artifact, model_path)
    with pytest.raises(ValueError, match="differs from the cutoff reconstructed"):
        _score(matched_case, sample_user_id="mallory", session_id="impostor")


def test_siamese_reference_uses_evaluation_batching_and_float32_scores():
    class RecordingModel(_TinySiamese):
        batches: list[int] = []

        def encode(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
            self.batches.append(len(sequences))
            return super().encode(sequences, lengths)

    model = RecordingModel()
    score = inference._score_model(
        model, model_type="siamese_tcn", features=MouseSequenceFeatureConfig(),
        query=torch.full((1, 8, 2), 0.3), query_length=8,
        genuine_training=torch.full((40, 8, 2), 0.8),
        genuine_lengths=torch.full((40,), 8), batch_size=32,
    )
    assert model.batches == [32, 8, 1]
    assert score == float(np.float32(score))
