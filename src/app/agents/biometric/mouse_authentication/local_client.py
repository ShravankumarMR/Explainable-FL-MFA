from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LocalValidationResult:
    threshold: float
    metrics: Any


@dataclass(frozen=True)
class LocalTestResult:
    metrics: Any
    labels: np.ndarray
    probabilities: np.ndarray


class BilstmLocalClient:
    """Adapter exposing FL-ready local methods for the BiLSTM-CNN flow."""

    @staticmethod
    def local_train(*, trainer: Any, train_loader: Any, validation_loader: Any) -> dict[str, list[Any]]:
        return trainer.fit(train_loader=train_loader, validation_loader=validation_loader)

    @staticmethod
    def local_validate(*, trainer: Any, validation_loader: Any) -> LocalValidationResult:
        threshold = float(trainer.calibrate_decision_threshold(validation_loader))
        metrics = trainer.evaluate(validation_loader)
        return LocalValidationResult(threshold=threshold, metrics=metrics)

    @staticmethod
    def local_test(*, trainer: Any, test_loader: Any) -> LocalTestResult:
        metrics = trainer.evaluate(test_loader)
        labels, probabilities = trainer.collect_evaluation_outputs(test_loader)
        return LocalTestResult(metrics=metrics, labels=labels, probabilities=probabilities)


class SiameseLocalClient:
    """Adapter exposing FL-ready local methods for the Siamese-TCN flow."""

    @staticmethod
    def local_train(*, trainer: Any, bundle: Any) -> dict[str, list[Any]]:
        return trainer.fit(bundle)

    @staticmethod
    def local_validate(*, trainer: Any, validation_loader: Any) -> LocalValidationResult:
        threshold = float(trainer.calibrate_decision_threshold(validation_loader))
        metrics = trainer.evaluate(validation_loader)
        return LocalValidationResult(threshold=threshold, metrics=metrics)

    @staticmethod
    def local_test(*, trainer: Any, test_loader: Any) -> LocalTestResult:
        metrics = trainer.evaluate(test_loader)
        labels, probabilities = trainer.collect_evaluation_outputs(test_loader)
        return LocalTestResult(metrics=metrics, labels=labels, probabilities=probabilities)
