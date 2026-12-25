from __future__ import annotations

from app.agents.federated_learning.biometric.fl_trainer import _should_stop_early


def test_should_stop_early_when_validation_metrics_collapse() -> None:
    history = [
        {"global": {"weighted_accuracy": 0.80, "weighted_f1": 0.70}, "banks": {"bank_a": {"validation": {"f1": 0.85, "roc_auc": 0.90}}, "bank_b": {"validation": {"f1": 0.82, "roc_auc": 0.88}}}},
        {"global": {"weighted_accuracy": 0.77, "weighted_f1": 0.67}, "banks": {"bank_a": {"validation": {"f1": 0.80, "roc_auc": 0.85}}, "bank_b": {"validation": {"f1": 0.78, "roc_auc": 0.80}}}},
        {"global": {"weighted_accuracy": 0.62, "weighted_f1": 0.45}, "banks": {"bank_a": {"validation": {"f1": 0.46, "roc_auc": 0.60}}, "bank_b": {"validation": {"f1": 0.40, "roc_auc": 0.58}}}},
        {"global": {"weighted_accuracy": 0.55, "weighted_f1": 0.38}, "banks": {"bank_a": {"validation": {"f1": 0.38, "roc_auc": 0.52}}, "bank_b": {"validation": {"f1": 0.35, "roc_auc": 0.49}}}},
    ]

    assert _should_stop_early(
        history,
        patience=2,
        min_delta=0.05,
        min_validation_f1=0.5,
        min_validation_roc_auc=0.7,
    ) is True


def test_should_not_stop_early_when_metrics_are_stable() -> None:
    history = [
        {"global": {"weighted_accuracy": 0.79, "weighted_f1": 0.70}, "banks": {"bank_a": {"validation": {"f1": 0.82, "roc_auc": 0.90}}, "bank_b": {"validation": {"f1": 0.79, "roc_auc": 0.88}}}},
        {"global": {"weighted_accuracy": 0.81, "weighted_f1": 0.72}, "banks": {"bank_a": {"validation": {"f1": 0.84, "roc_auc": 0.91}}, "bank_b": {"validation": {"f1": 0.80, "roc_auc": 0.89}}}},
        {"global": {"weighted_accuracy": 0.80, "weighted_f1": 0.71}, "banks": {"bank_a": {"validation": {"f1": 0.83, "roc_auc": 0.90}}, "bank_b": {"validation": {"f1": 0.81, "roc_auc": 0.90}}}},
    ]

    assert _should_stop_early(
        history,
        patience=2,
        min_delta=0.05,
        min_validation_f1=0.5,
        min_validation_roc_auc=0.7,
    ) is False
