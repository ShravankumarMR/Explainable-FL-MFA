from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from app.agents.federated_learning.biometric.fl_trainer import (
    FederatedRunConfig,
    run_federated_training,
)


router = APIRouter()


class BiometricFederatedRunRequest(BaseModel):
    rounds: int = Field(default=3, ge=1)
    local_epochs: int = Field(default=2, ge=1)
    model_type: Literal["bilstm_cnn", "siamese_tcn"] = "bilstm_cnn"
    random_seed: int = 42
    split_seed: int | None = Field(default=None, ge=0)
    output_root: str = "outputs/federated_learning_api"
    debug: bool = False
    personalization_mode: Literal["blend", "finetune", "none"] = "blend"
    personalization_alpha: float = Field(default=0.7, ge=0.0, le=1.0)
    enable_secure_aggregation: bool = True
    secure_mode: Literal["clip_noise", "update_clip_noise", "noise_only", "none"] = "clip_noise"
    secure_max_norm: float = Field(default=10.0, gt=0.0)
    secure_sigma: float = Field(default=1e-3, ge=0.0)
    max_validation_far: float | None = Field(default=None, ge=0.0, le=1.0)
    heldout_validation_fraction: float | None = Field(default=None, gt=0.0, lt=1.0)
    evaluate_test_each_round: bool = True
    bank_a_target_user_id: str | None = None
    bank_b_target_user_id: str | None = None
    enable_security_defense: bool = False


@router.post("/run")
def run_biometric_federated_training(
    request: BiometricFederatedRunRequest,
) -> dict[str, Any]:
    config = FederatedRunConfig(**request.model_dump())
    return run_federated_training(config)