from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from app.agents.federated_learning.biometric import matched_evaluation as matched
from app.agents.federated_learning.biometric import evaluation
from app.agents.federated_learning.biometric import anomaly
from app.agents.biometric.mouse_authentication.tcn_siamese_trainer import SiameseDataBundle


def _summary(model_type: str = "siamese_tcn") -> dict:
    return {
        "config": {
            "model_type": model_type, "bank_a_target_user_id": "alice",
            "bank_b_target_user_id": "bob", "random_seed": 42, "split_seed": 7,
            "local_epochs": 2, "learning_rate": 0.001, "weight_decay": 0.0001,
            "early_stopping_patience": 3, "early_stopping_min_delta": 0.001,
            "heldout_validation_fraction": 0.2, "max_validation_far": None,
            "fl_loss": "focal", "evaluate_test_each_round": False,
            "pretrained_checkpoint": None,
        },
        "initialization_type": "random",
        "transfer_learning": {"enabled": False, "initialization_type": "random"},
        "rounds": [
            {"round": 1, "banks": {"bank_a": {}, "bank_b": {}}},
            {"round": 2, "banks": {"bank_a": {}, "bank_b": {}}},
        ],
    }


def _metric_payload() -> dict:
    return {**{key: 0.5 for key in matched._METRICS},
            "decision_threshold": 0.7, "eer_threshold": 0.3, "identifier": "private"}


@dataclass(frozen=True)
class _Bundle:
    timing_scaler: object
    movement_scaler: object
    validation_loader: object
    test_loader: object
    session_val_loader: object
    session_test_loader: object


class _Dataset:
    def __init__(self, split):
        self.split = split
        self._labels = torch.tensor([0.0, 1.0])
        self._event_counts = torch.tensor([1, 2])

    def __len__(self):
        return 2

    def __getitem__(self, index):
        return self._labels[index]


@pytest.fixture
def harness(monkeypatch):
    summary = _summary()
    events: list = []
    scaler = SimpleNamespace(mean=np.array([1.0], dtype=np.float32), std=np.array([2.0], dtype=np.float32))
    loader = DataLoader(_Dataset("validation"), batch_size=2, shuffle=False)
    test_loader = DataLoader(_Dataset("test"), batch_size=2, shuffle=False)
    bundles = {}

    def read_json(path):
        if path.name == "federated_run_summary.json":
            return summary
        return {
            "bank": path.parent.name, "round": 2, "calibration_split": "validation",
            "preprocessing": {"split_seed": 7, "validation_fraction": 0.2,
                              "heldout_validation_fraction": 0.2},
        }

    def weights(path, round_index, model):
        events.append(("load", path.parent.name, round_index))
        value = {"global": 1.0, "bank_a": 3.0, "bank_b": 5.0}[path.parent.name]
        return {"weight": torch.tensor([value]), "counter": torch.tensor(1)}

    class Client:
        def __init__(self, *, bank_name, target_user_id, **kwargs):
            self.bank = bank_name
            self.events_path = Path("data") / bank_name / "events.csv"

        def local_train(self, initial, **kwargs):
            events.append(("train", self.bank, initial["weight"].item(), kwargs))
            initial["weight"].add_(10)
            bundle = _Bundle(
                timing_scaler=scaler, movement_scaler=scaler, validation_loader=loader,
                test_loader=test_loader, session_val_loader=loader, session_test_loader=test_loader,
            )
            bundles[self.bank] = bundle
            return SimpleNamespace(weights=initial), bundle

    def calibrate(*, bank_name, model_type, model_weights, data_bundle, **kwargs):
        assert data_bundle.validation_loader is bundles[bank_name].validation_loader
        assert data_bundle.session_val_loader is bundles[bank_name].session_val_loader
        assert (data_bundle.session_test_loader if model_type == "siamese_tcn" else data_bundle.test_loader) is None
        value = model_weights["weight"].item()
        threshold = value / 100
        events.append(("calibrate", bank_name, value, threshold))
        return SimpleNamespace(
            threshold=threshold, payload={"decision_threshold": threshold}, validation_artifacts=SimpleNamespace(
                labels=np.array([0, 1]), probabilities=np.array([0.2, 0.8]), metrics=_metric_payload()),
        )

    def evaluate(*, bank_name, model_weights, data_bundle, split_name, decision_threshold, **kwargs):
        assert data_bundle is bundles[bank_name]
        value = model_weights["weight"].item()
        events.append(("evaluate", bank_name, split_name, value, decision_threshold))
        return SimpleNamespace(labels=np.array([0, 1]), probabilities=np.array([0.2, 0.8]),
                               metrics=_metric_payload())

    monkeypatch.setattr(matched, "_read_json", read_json)
    monkeypatch.setattr(matched, "latest_round", lambda root: 2)
    monkeypatch.setattr(matched, "initialize_global_model", lambda **kwargs: object())
    monkeypatch.setattr(matched, "_load_weights", weights)
    monkeypatch.setattr(matched, "_file_sha256", lambda path: "0" * 64)
    monkeypatch.setattr(matched, "_bank_feature_scalers", lambda *args: (scaler, scaler))
    monkeypatch.setattr(matched, "_seed_everything", lambda seed: None)
    monkeypatch.setattr(matched, "FederatedBiometricClient", Client)
    monkeypatch.setattr(matched, "calibrate_bank_threshold", calibrate)
    monkeypatch.setattr(matched, "evaluate_model_split", evaluate)
    monkeypatch.setattr(Path, "is_file", lambda self: True)
    monkeypatch.setattr(matched, "resolve_bank_paths", lambda bank_name, project_root: SimpleNamespace(
        bank_data_dir=Path("data") / bank_name, events_path=Path("data") / bank_name / "events.csv"))
    return summary, events


@pytest.mark.parametrize("model_type", ["siamese_tcn", "bilstm_cnn"])
@pytest.mark.parametrize("final_test", [False, True])
def test_matched_models_are_independently_calibrated_and_isolated(harness, model_type, final_test):
    summary, events = harness
    summary["config"]["model_type"] = model_type
    result = matched.evaluate_matched(
        "synthetic_run", project_root=".", bank_a_target_user_id="alice",
        bank_b_target_user_id="bob", final_test=final_test, blend_alpha=0.5,
    )
    assert result["evaluation_split"] == ("test" if final_test else "validation")
    assert [event[2] for event in events if event[0] == "train"] == [1.0, 1.0]
    assert [(event[1], event[2]) for event in events if event[0] == "calibrate"] == [
        ("bank_a", 1.0), ("bank_a", 2.0), ("bank_a", 11.0),
        ("bank_b", 1.0), ("bank_b", 3.0), ("bank_b", 11.0),
    ]
    evaluated = [event for event in events if event[0] == "evaluate"]
    assert len(evaluated) == (6 if final_test else 0)
    assert all(event[2] == "test" and event[4] == event[3] / 100 for event in evaluated)
    for bank in result["banks"].values():
        assert set(bank) == {"global", "blend", "finetune"}
        assert all(set(metrics) == set(matched._METRICS) for metrics in bank.values())
    assert "alice" not in str(result) and "bob" not in str(result)
    assert "threshold" not in str(result) and "private" not in str(result)
    assert not result["paired_deltas"]["bank_a"]["available"]


def test_final_test_rejects_prior_round_testing_before_training(harness):
    summary, events = harness
    summary["config"]["evaluate_test_each_round"] = True
    with pytest.raises(ValueError, match="disabled"):
        matched.evaluate_matched("run", bank_a_target_user_id="alice", bank_b_target_user_id="bob", final_test=True)
    assert not events
    summary["config"]["evaluate_test_each_round"] = False
    summary["rounds"][0]["banks"]["bank_a"]["test_global_model"] = {}
    with pytest.raises(ValueError, match="disabled"):
        matched.evaluate_matched("run", bank_a_target_user_id="alice", bank_b_target_user_id="bob", final_test=True)
    assert not events


@pytest.mark.parametrize("model_type", ["siamese_tcn", "bilstm_cnn"])
@pytest.mark.parametrize("final_test", [False, True])
def test_optional_anomaly_uses_bank_private_paths_and_ordered_split(
    harness, monkeypatch, tmp_path, model_type, final_test
):
    summary, events = harness
    summary["config"]["model_type"] = model_type
    def fit(bundle, *, output_path, random_seed):
        assert (bundle.session_test_loader if model_type == "siamese_tcn" else bundle.test_loader) is None
        assert output_path.parent.name in ("bank_a", "bank_b")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": {"weight": torch.tensor([1.0])}}, output_path)
        events.append(("anomaly_fit", output_path.parent.name))
        return object(), 0.5
    def score(model, dataset):
        events.append(("anomaly_score", dataset.split))
        return np.array([0.1, 0.9])
    monkeypatch.setattr(anomaly, "fit_bank_anomaly", fit)
    monkeypatch.setattr(anomaly, "score_bank_anomaly", score)
    result = matched.evaluate_matched(
        "run", project_root=".", bank_a_target_user_id="alice", bank_b_target_user_id="bob",
        final_test=final_test, anomaly_root=tmp_path / "private_anomaly_run")
    assert [event[1] for event in events if event[0] == "anomaly_score"] == [
        "test" if final_test else "validation"] * 2
    assert [event[1] for event in events if event[0] == "anomaly_fit"] == ["bank_a", "bank_b"]
    assert set(result["policies"]["bank_a"]) == {"global", "blend", "finetune"}
    variants = result["policies"]["bank_a"]["global"]["variants"]
    assert set(variants) == {"similarity_only", "independent_anomaly", "independent_three_signal"}
    assert variants["independent_three_signal"]["review_rate"] == 0.5
    assert variants["independent_three_signal"]["coverage"] == 0.5
    assert result["random_seed"] == 42 and result["split_seed"] == 7
    for bank in ("bank_a", "bank_b"):
        anomaly_path = tmp_path / "private_anomaly_run" / bank / "independent_anomaly.pt"
        private_anomaly = torch.load(anomaly_path, weights_only=True)
        assert private_anomaly["provenance"]["bank"] == bank
        assert private_anomaly["provenance"]["condition"] == "independent_anomaly"
        assert private_anomaly["quality_cutoff"]["event_count_cutoff"] == 2
        for condition in ("global", "blend", "finetune"):
            path = tmp_path / "private_anomaly_run" / bank / f"{condition}_model.pt"
            artifact = torch.load(path, weights_only=True)
            assert artifact["condition"] == condition
            assert "decision_threshold" in artifact["calibration"]
            assert artifact["provenance"]["condition"] == condition
            assert artifact["provenance"]["bank"] == bank
            assert artifact["quality_cutoff"]["event_count_cutoff"] == 2
    assert "threshold" not in str(result) and "private_anomaly_run" not in str(result)


def test_rejects_mismatched_target_and_initialization(harness):
    summary, events = harness
    with pytest.raises(ValueError, match="target"):
        matched.evaluate_matched("run", bank_a_target_user_id="wrong", bank_b_target_user_id="bob")
    summary["transfer_learning"]["enabled"] = True
    with pytest.raises(ValueError, match="initialization"):
        matched.evaluate_matched("run", bank_a_target_user_id="alice", bank_b_target_user_id="bob")
    assert not events


def test_rejects_unrecorded_targets_and_pretrained_mismatch(harness):
    summary, events = harness
    summary["config"]["bank_a_target_user_id"] = None
    with pytest.raises(ValueError, match="target"):
        matched.evaluate_matched("run", bank_a_target_user_id="alice", bank_b_target_user_id="bob")
    summary["config"]["bank_a_target_user_id"] = "alice"
    summary["initialization_type"] = "pretrained"
    summary["transfer_learning"] = {
        "enabled": True, "initialization_type": "pretrained", "model_type": "siamese_tcn",
        "path": str(Path("another.pt").resolve()), "missing_keys": [], "unexpected_keys": [],
    }
    summary["config"]["pretrained_checkpoint"] = "source.pt"
    with pytest.raises(ValueError, match="path"):
        matched.evaluate_matched("run", bank_a_target_user_id="alice", bank_b_target_user_id="bob",
                                 project_root=".")
    assert not any(event[0] == "train" for event in events)


def test_rejects_mismatched_split_and_scaler(harness, monkeypatch):
    summary, events = harness
    summary["config"]["split_seed"] = 99
    with pytest.raises(ValueError, match="split metadata"):
        matched.evaluate_matched("run", bank_a_target_user_id="alice", bank_b_target_user_id="bob", project_root=".")
    assert not any(event[0] == "calibrate" for event in events)
    summary["config"]["split_seed"] = 7
    wrong = SimpleNamespace(mean=np.array([9.0]), std=np.array([2.0]))
    monkeypatch.setattr(matched, "_bank_feature_scalers", lambda *args: (wrong, wrong))
    with pytest.raises(ValueError, match="scalers"):
        matched.evaluate_matched("run", bank_a_target_user_id="alice", bank_b_target_user_id="bob", project_root=".")


def test_rejects_shuffled_evaluation_loader():
    bundle = SimpleNamespace(validation_loader=DataLoader([0, 1], shuffle=True))
    with pytest.raises(ValueError, match="stable order"):
        matched._ordered_loader(bundle, "bilstm_cnn", "validation")


def test_paired_model_intervals_use_the_same_sessions():
    labels = np.array([0, 1] * 20)
    baseline = labels.astype(bool)
    blend = baseline.copy()
    blend[0] = True
    tuned = baseline.copy()
    tuned[1] = False
    result = matched._paired_model_deltas(
        labels, {"global": baseline, "blend": blend, "finetune": tuned}, 42)
    assert result["available"]
    comparisons = result["comparisons"]
    assert comparisons["blend_minus_global"]["far"]["point"] == pytest.approx(0.05)
    assert comparisons["finetune_minus_global"]["frr"]["point"] == pytest.approx(0.05)
    assert comparisons["blend_minus_global"]["far"]["replicates_requested"] == 500
    assert "threshold" not in str(result)


def test_checkpoint_round_and_tensor_integrity(monkeypatch):
    model = torch.nn.Linear(2, 1)
    valid = {"round": 2, "model_state_dict": deepcopy(model.state_dict())}
    monkeypatch.setattr(matched.torch, "load", lambda *args, **kwargs: valid)
    matched._load_weights(Path("model.pt"), 2, model)
    with pytest.raises(ValueError, match="round"):
        matched._load_weights(Path("model.pt"), 3, model)
    valid["model_state_dict"]["weight"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="Invalid checkpoint tensor"):
        matched._load_weights(Path("model.pt"), 2, model)


@pytest.mark.parametrize("model_type", ["siamese_tcn", "bilstm_cnn"])
def test_real_calibration_and_frozen_threshold_dispatch(monkeypatch, model_type):
    features = matched.MouseSequenceFeatureConfig()
    training = matched.MouseAuthenticationTrainingConfig()
    scaler = SimpleNamespace(mean=np.array([0.0]), std=np.array([1.0]))
    loader = DataLoader([0, 1, 2, 3], batch_size=4)
    if model_type == "siamese_tcn":
        bundle = SiameseDataBundle(
            pair_train_loader=loader, session_val_loader=loader, session_test_loader=loader,
            train_sequences=np.zeros((4, 1, 1)), train_lengths=np.ones(4),
            train_labels=np.array([0, 1, 0, 1]), train_size=4, validation_size=4,
            test_size=4, timing_scaler=scaler, movement_scaler=scaler,
        )
    else:
        bundle = SimpleNamespace(validation_loader=loader, test_loader=loader,
                                 timing_scaler=scaler, movement_scaler=scaler)
    seen = []

    def build(**kwargs):
        return kwargs["model_weights"]["weight"].item()

    def score(*, trainer, split_name, **kwargs):
        seen.append((trainer, split_name))
        scores = [0.1, 0.2, 0.6, 0.8] if trainer == 1 else [0.05, 0.6, 0.1, 0.9]
        return np.array([0, 1, 0, 1], dtype=np.float32), np.array(scores, dtype=np.float32), 0.2

    monkeypatch.setattr(evaluation, "_build_bilstm_trainer", build)
    monkeypatch.setattr(evaluation, "_build_siamese_trainer", build)
    monkeypatch.setattr(evaluation, "_score_bilstm_split", score)
    monkeypatch.setattr(evaluation, "_score_siamese_split", score)
    common = dict(
        round_index=2, bank_name="bank_a", model_type=model_type, feature_config=features,
        bilstm_config=matched.MouseAuthenticationModelConfig(),
        siamese_config=matched.SiameseTCNModelConfig(), training_config=training, data_bundle=bundle,
    )
    calibrations = [
        evaluation.calibrate_bank_threshold(model_weights={"weight": torch.tensor(value)}, **common)
        for value in (1.0, 2.0)
    ]
    assert calibrations[0].threshold != calibrations[1].threshold
    assert seen == [(1.0, "validation"), (2.0, "validation")]
    # Siamese evaluation assigns its own decision threshold to its trainer.
    if model_type == "siamese_tcn":
        monkeypatch.setattr(evaluation, "_build_siamese_trainer", lambda **kwargs: SimpleNamespace(
            value=kwargs["model_weights"]["weight"].item()))
        monkeypatch.setattr(evaluation, "_score_siamese_split", lambda *, trainer, split_name, **kwargs: (
            seen.append((trainer.value, split_name)) or
            (np.array([0, 1, 0, 1], dtype=np.float32),
             np.array([0.05, 0.6, 0.1, 0.9], dtype=np.float32), 0.2)))
    result = evaluation.evaluate_model_split(
        split_name="test", model_weights={"weight": torch.tensor(2.0)},
        decision_threshold=calibrations[1].threshold, **common,
    )
    assert result.metrics["decision_threshold"] == calibrations[1].threshold
    assert seen[-1] == (2.0, "test")
