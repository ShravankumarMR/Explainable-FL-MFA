# FL Architecture Audit & Implementation Guide

## 2026-11 Update (FRR comparison)
- `--secure-mode update_clip_noise` is an opt-in simulation that clips and noises trainable parameter deltas before sample-weighted averaging; BatchNorm buffers are averaged separately and are not included in the clipping norm. The existing `clip_noise` whole-state mode remains the default for matched comparisons; neither mode establishes a privacy guarantee.
- Federated `--max-validation-far` selects validation recall under a FAR cap, with a reject-all sentinel when necessary; `--split-seed` fixes the data split separately from the model seed. Use `--skip-test-evaluation`, distinct output roots and multiple seeds/targets during comparisons.
- Bank-local `thresholds.json` stores the training scalers used by validation and runtime; never place them in shared global artifacts. Legacy runs retain their old inference behavior but must warn about mismatched calibration.
## Current FL Infrastructure (Status: EXISTS - Simulation-based)

### Existing Modules
**Location:** `src/app/agents/federated_learning/`
- `agent.py` — Integration boundary; exposes `score()` and `simulate_tabular()` methods
- `tabular/` — Flower-based simulation implementation

**Flower Dependencies:**
- `flwr>=1.12.0` in pyproject.toml
- CLI entrypoint: `fl-tabular-sim` → `app.agents.federated_learning.tabular.cli:main`

### Core FL Files (Tabular)
**Location:** `src/app/agents/federated_learning/tabular/`
1. `cli.py` — CLI argument parsing, main() entry
2. `simulation.py` — `SimulationConfig` + `run_federated_simulation()` (long-running, CPU-bound)
3. `data.py` — `TabularFederatedDataset` loader (IEEE-CIS & PaySim)
4. `flwr_bridge.py` — Flower integration:
   - `MaskedNumPyClient` — Vertical FL client (feature-masked)
   - `HorizontalNumPyClient` — Horizontal FL client (row-partitioned)
   - `TrackingFedAvg` — Custom aggregation strategy extending FedAvg
   - `build_client_fn()`, `build_horizontal_client_fn()`
   - `weighted_average()` aggregation function
5. `model.py` — LogisticFraudModel, ShallowFraudModel, training/eval logic
6. `partitioning.py` — Vertical & horizontal partition builders
7. `shap_utils.py` — SHAP attribution computation

### Bank Isolation (Data Pipeline)
**Location:** `src/app/data_engineering/pipelines/federated_bank_split.py`
- **Strategy:** Entity-based deterministic splitting (MD5 hash-stable, seed-reproducible)
- **Output Structure:** `data/processed/{dataset}/federated_data/bank_{a,b}/`
- **CLI:** `split-fraud-banks` → splits IEEE-CIS and PaySim into bank_a/bank_b
- **Isolation:** Entity-level (card, address for IEEE-CIS; nameOrig for PaySim)

### Output Conventions

**Artifacts Location:** `artifacts/federated/` (global) & `outputs/bank_{a,b}/`

**Files Generated:**
- `ieee_cis_global_model.pt` — Aggregated global model state-dict
- `aggregated_global_parameters.npz` — Raw numpy arrays
- `vertical_partition_map.json` — Feature ownership metadata
- `shap_summary.json` — Global + per-client SHAP attributions
- `federated_metrics.json` — Round history + final eval

**Bank-specific outputs:**
- `outputs/bank_a/checkpoints/` — Per-bank model checkpoints
- `outputs/bank_a/metrics/federated/` — Per-bank metrics

### Orchestration & CLI Scripts
**Location:** `scripts/`
- `run_api.ps1` — FastAPI (uvicorn on :8000)
- `run_streamlit.ps1` — Dashboard
- `run_tests.ps1` — Test runner

**Simulated (not distributed):**
- Current impl = `fl.simulation.start_simulation()` (all clients in-process)
- No actual server-client networking (Flower over gRPC)
- No secure aggregation, differential privacy, or personalization

### Settings & Defaults
**Location:** `src/app/core/settings.py`
- `federated_rounds: int = 5`
- `federated_min_clients: int = 3`

## GAP: What Doesn't Exist (Needed for Distributed FL)

1. **No Server:**
   - No `flwr.server.Server` with SecAgg, custom strategies
   - No endpoint listening on bank-specific ports
   - No server state management (global model, round history)

2. **No Client Orchestration:**
   - No client discovery/registration mechanism
   - No bank-specific client processes
   - No secure client-server communication (TLS/mTLS)

3. **No Personalization:**
   - No per-bank model fine-tuning
   - No local adaptation post-aggregation
   - No federated multi-task learning

4. **No Security:**
   - No differential privacy injection
   - No Byzantine-robust aggregation
   - No client data validation/sanitization
   - No model update verification

5. **No Real Network:**
   - No gRPC channels (currently all in-process simulation)
   - No async client/server communication
   - No fault tolerance or retry logic

## Required New File Paths (for Distributed Architecture)

### Server Infrastructure
```text
src/app/agents/federated_learning/server/
├── server.py                      # Server orchestration + strategy
├── aggregation.py                 # Custom aggregation (secure, Byzantine-robust)
├── state_manager.py               # Global model + round state persistence
└── endpoints.py                   # FastAPI routes for bank-specific endpoints
```

### Client Infrastructure
```text
src/app/agents/federated_learning/client/
├── client.py                      # Client-side training loop + communication
├── registry.py                    # Client discovery & registration
├── secure_communication.py        # TLS/mTLS client setup
└── local_personalization.py       # Post-aggregation fine-tuning
```

### Security & Privacy
```text
src/app/agents/federated_learning/security/
├── differential_privacy.py        # DP parameter injection
├── secure_aggregation.py          # Threshold/verifiable aggregation
├── byzantine_robust.py            # Byzantine-resistant aggregation
└── model_validation.py            # Update integrity checking
```

### Orchestration & Coordination
```text
src/app/agents/federated_learning/orchestration/
├── coordinator.py                 # FL round coordination
├── bank_isolation.py              # Bank-level separation enforcement
└── federation_config.py           # Bank topology + round scheduling
```

### Testing & Simulation
```text
tests/integration/fl/
├── test_server_client_flow.py     # E2E distributed simulation
├── test_bank_isolation.py         # Verify bank data/model separation
└── test_security.py               # DP/secure aggregation validation
```

## Reusable Patterns

1. **Partitioning:** `build_vertical_partitions()`, `build_horizontal_partitions()`
2. **Model Ops:** `model_to_ndarrays()`, `ndarrays_to_model()`
3. **Aggregation Metric:** `weighted_average()`
4. **Bank Split Logic:** Entity-stable hashing + MD5 reproducibility
5. **Client Factory:** `build_client_fn()` signature (extend with bank context)

## Config for Distributed FL

New settings to add:
```python
fl_server_host: str = "0.0.0.0"
fl_server_port: int = 8080
fl_num_bank_clients: int = 3  # per bank
fl_secure_aggregation_enabled: bool = False
fl_differential_privacy_epsilon: float | None = None
fl_bank_isolation_strict: bool = True
fl_client_tls_cert_path: str | None = None
```

## 2026-05 Update (Biometric FL)
- New biometric FL stack now exists under `src/app/agents/federated_learning/biometric/` (`fl_trainer.py`, `fl_client.py`, `fedavg_server.py`, `secure_aggregation.py`, `security.py`, `personalization.py`, `evaluation.py`).
- Reliable smoke run command from venv: `python -m app.agents.federated_learning.biometric.fl_trainer --rounds 1 --local-epochs 1 --model-type siamese_tcn --output-root outputs/federated_learning_smoke --personalization-mode none`.
- Module-run warning may appear because package `__init__.py` imports `main` from `fl_trainer`; this warning is non-fatal when outputs and summary files are produced.

## 2026-05-24 Update (Monitoring UI)
- Streamlit now includes a dedicated `FL Security Monitoring` page with round-wise global metrics, client ROC-AUC/EER trajectories, security-event charts, baseline-vs-defended toggle views, and round expanders for raw metrics.
- Presentation-focused explicit comparison charts were added for baseline vs defended client curves with final-point delta annotations.
- Detailed implementation notes are captured in `.github/memory/streamlit-fl-security-monitoring-dashboard.md`.

## 2026-09 Update (HTTP control surface)
- Added `src/app/api/main.py` and `src/app/api/routes/biometric_fl.py`.
- `POST /fl/biometric/run` exposes typed configuration for the existing two-bank biometric trainer.
- This mode is synchronous and API-hosted; it does not claim separate networked bank clients or production secure aggregation.

## 2026-09 Update (Biometric transfer learning and test center)
- `FedAvgServerConfig.pretrained_checkpoint` now supports strict loading of an existing biometric state dict before round 1.
- `FederatedRunConfig` defaults to `siamese_tcn`; random initialization is used unless `--pretrained-checkpoint` is supplied explicitly.
- Run summaries and global metrics record transfer metadata including the resolved checkpoint and loaded/missing/unexpected key counts.
- The Streamlit `Biometric Test Center` supports central, Bank A, and Bank B model selection over existing mouse sessions only.

## 2026-09 Update (FL initialization policy)
- Primary biometric FL experiments use random initialization so the comparison is not biased toward either bank.
- Both banks receive the same server-created model state at round 1.
- Public-data pretrained checkpoints are optional comparison conditions and must be separate from Bank A and Bank B users.
- A checkpoint trained only on one participating bank must not be used as the initial global model.

## 2026-09 Update (Initialization comparison and confidence)
- The biometric trainer now uses random initialization when `--pretrained-checkpoint` is omitted; it no longer silently discovers an older checkpoint.
- Run summaries persist `initialization_type`, and comparison experiments should use distinct output roots such as `biometric_fl_siamese_tcn_random` and `biometric_fl_siamese_tcn_pretrained`.
- Validation threshold artifacts persist Platt-style confidence calibration parameters when validation contains both classes; legacy artifacts use identity calibration.
- The Biometric Test Center scores the same session against selected random/pretrained run roots and reports raw score, calibrated confidence, threshold, and margin.

## 2026-09 Update (Biometric label semantics)
- Nullable `is_illegal` is legality metadata, separate from the authentication label used for genuine/impostor training.
- Unknown target-user test legality is excluded from supervised evaluation; non-target sessions remain impostors by identity.
- Siamese enrollment uses only resolved genuine sessions for reference embeddings and normalization.

## 2026-09 Update (Biometric numerical stability)
- BiLSTM-CNN local training now clips gradients to a global norm of 1.0 and rejects non-finite logits, losses, gradients, and probabilities.
- FedAvg and secure aggregation reject non-finite client or aggregated tensors before they reach round evaluation.
- Regression validation: `python -m pytest tests/unit tests/integration` passed 10 tests.
- Mouse feature construction now replaces non-finite values and clips normalized features to `[-10, 10]` before dataloaders are created.
- Secure aggregation now leaves integer state buffers unchanged instead of adding floating-point noise to them.

## 2026-11 Update (Biometric policy evaluation and bank-local artifacts)
- `src/app/agents/federated_learning/biometric/policy.py` implements the similarity-only, similarity-plus-anomaly, full three-signal, and high-similarity override policies.
- Runtime user references and anomaly baselines are constructed only from genuine training sessions. The anomaly threshold uses median plus three scaled MADs, with a 95th-percentile fallback for zero MAD.
- Legacy fallback quality uses `min(event_count / 16, 1)` with threshold `0.75`; the corrected policy experiment instead uses the bank-local cutoff calibrated from validation event counts.
- `policy_experiment.py` provides the `evaluate-biometric-policy` entry point. It evaluates one existing Siamese-TCN FL run on identical bank test sessions and writes aggregate/per-bank metrics to `outputs/biometric_policy_evaluation/policy_comparison.json`; profile and threshold values are not exported.
- Global round checkpoints contain shared model/global metrics only; validation thresholds remain in each bank's directory. The same-bank threshold file is used to score central models.
- `secure_aggregation.add_noise()` excludes BatchNorm `running_var` buffers; aggregation clamps any remaining non-positive values to a positive floor and records the correction count.
- These controls verify direct artifact/path boundaries in an in-process simulation. They do not prove cryptographic privacy or protect against information inference from model updates.

## 2026-11 Update (Mouse evaluation identity constraint)
- The legacy subject-disjoint test selector could duplicate target-user illegal source-test sessions in the impostor cohort. The corrected selector excludes the target identity from the non-target impostor candidate set; a regression test covers this.
- Current source data has four non-target source-test identities per bank, all also represented in training. With `heldout_validation_fraction=0.2`, target sessions are partitioned by session and non-target impostor identities are partitioned between calibration and final test. Train-to-test impostor identity separation is not enforced and must not be claimed.
- The policy evaluator records this scope in `experiment.identity_protocol`. The previous 339-session policy artifact is superseded; use a fresh output root for the corrected run.
- Local policy experiments use up to 20 epochs, validation-EER patience 3, minimum delta 0.001, best-weight restoration, and a 10% validation review target. Test evaluation stays disabled during hyperparameter selection.
