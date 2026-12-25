from __future__ import annotations

from app.agents.federated_learning.biometric.fl_trainer import FederatedRunConfig, _parse_args


def test_federated_training_defaults_prioritize_focal_loss_for_imbalance() -> None:
    config = FederatedRunConfig()

    assert config.fl_loss == "focal"


def test_federated_cli_accepts_validation_only_comparison_controls() -> None:
    args = _parse_args([
        "--secure-mode", "update_clip_noise", "--max-validation-far", "0.05",
        "--random-seed", "7", "--split-seed", "42", "--skip-test-evaluation",
    ])
    assert args.secure_mode == "update_clip_noise"
    assert args.max_validation_far == 0.05
    assert args.random_seed == 7
    assert args.split_seed == 42
    assert args.skip_test_evaluation
