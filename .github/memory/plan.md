## Plan: Biometric Cross-Silo FL Upgrade

Upgrade the existing bank-isolated mouse-authentication pipeline into a true server-client federated training stack using FedAvg, secure-aggregation simulation, per-round biometric evaluation, personalization, and attack-resilience checks, while preserving strict Bank-A/Bank-B data isolation and existing local-training behavior.

**Steps**
1. Phase 1 - Foundation and package wiring
1.1 Add a biometric FL package under src/app/agents/federated_learning/biometric with explicit module boundaries for server, client, trainer, evaluation, secure aggregation, personalization, and security policy.
1.2 Add a dedicated CLI entrypoint in pyproject.toml that launches federated rounds without changing existing commands.
1.3 Add a shared run-config dataclass (or module-level config parser) for rounds, local epochs, model type (bilstm_cnn or siamese_tcn), seeds, secure-agg params, personalization params, and security flags.
1.4 Add deterministic seeding utility used by server and every client round (Python random, NumPy, torch CPU/GPU).

2. Phase 2 - FedAvg server core
2.1 Implement fedavg_server.py with initialize_global_model, aggregate_weights, broadcast_global_model, and save_global_checkpoint.
2.2 Use weighted averaging by client sample counts n_k/N over state_dict tensors only; reject missing/mismatched key sets.
2.3 Keep architecture-aware initialization:
- bilstm_cnn -> MouseAuthenticationModel bootstrap
- siamese_tcn -> SiameseTCNModel bootstrap
2.4 Keep secure aggregation pluggable: pre-aggregation transform hook invoked per-client update before FedAvg.
2.5 Save global model per round under outputs/federated_learning/round_{r}/global/model.pt with round metadata and aggregation diagnostics.

3. Phase 3 - FL client update logic
3.1 Implement fl_client.py with a bank-bound client class that accepts bank_name and model_type; hard fail if bank_name not in allowed list.
3.2 Reuse existing local adapters:
- BilstmLocalClient local_train/local_validate/local_test
- SiameseLocalClient local_train/local_validate/local_test
3.3 Implement local_train(global_model) to load global weights, train for E local epochs on bank-only dataloaders, calibrate threshold on local validation, then compute and return:
- updated model weights
- sample count
- validation metrics
- threshold artifact for frozen per-round testing
3.4 Implement compute_weight_update to return both full weights and optional delta for security checks.
3.5 Enforce isolation by resolving data only via bank-aware path utilities and never reading another bank folder.

4. Phase 4 - Orchestrator and round lifecycle
4.1 Implement fl_trainer.py as the canonical runtime coordinator.
4.2 Per round: server broadcast -> each bank local train/validate -> optional security filtering -> secure-agg transform -> FedAvg -> per-bank test eval -> write outputs.
4.3 Round outputs must follow strict structure:
- outputs/federated_learning/round_{r}/bank_a/model.pt, metrics.json, thresholds.json
- outputs/federated_learning/round_{r}/bank_b/model.pt, metrics.json, thresholds.json
- outputs/federated_learning/round_{r}/global/model.pt, metrics.json, thresholds.json
4.4 Add a federated run manifest (for all rounds) with config snapshot, accepted/rejected client updates, sample counts, and convergence traces in debug mode.

5. Phase 5 - Secure aggregation simulation
5.1 Implement secure_aggregation.py with:
- clip_weights(weights, max_norm)
- add_noise(weights, sigma)
- secure_aggregate()
5.2 Default mode: clipping plus Gaussian noise; optional mode: noise-only.
5.3 Make this simulation explicitly non-cryptographic in logs/docs.
5.4 Apply transforms only to transmitted updates/weights, not raw data; preserve reproducibility by seeding noise generator.

6. Phase 6 - Per-round biometric evaluation and frozen thresholds
6.1 Implement evaluation.py with evaluate_model, compute_eer, and compute_far_frr wrappers that reuse existing metric primitives where possible.
6.2 For each round and each bank, evaluate global model on that bank test set using a frozen threshold artifact generated and stored in the same round.
6.3 Ensure metrics payload includes: accuracy, precision, recall, f1, roc_auc, eer, far, frr, plus threshold values used.
6.4 Store per-bank metrics separately and global summary metrics in each round folder.

7. Phase 7 - Personalization layer
7.1 Implement personalization.py with:
- personalize_model(global_model, local_model, alpha)
- finetune_local_model(global_model, local_data)
7.2 Support both options in configuration:
- local fine-tuning after each round or at final round
- weighted blending of global and local weights
7.3 Output personalized bank models and evaluation metrics without altering shared global weights.

8. Phase 8 - Attack simulation and defense
8.1 Implement security.py with:
- detect_anomalous_update
- reject_client_update
- clip_updates
8.2 Provide two mechanisms (opt-in flags, off by default):
- data poisoning simulation via label noise injection on a selected bank
- model poisoning defense via update norm and deviation checks against current global model
8.3 Record security events per round (what was injected/detected/rejected) in round metrics.

9. Phase 9 - Integrate existing train scripts without regressions
9.1 Update bilstm_cnn_train.py and siamese_tcn_train.py to accept federated_mode behavior path that can return state_dict and metrics payload to FL orchestrator.
9.2 Preserve existing standalone CLI behavior and output structure when federated_mode is not enabled.
9.3 Ensure Siamese reference_embedding handling remains correct in FL and personalization flows.

10. Phase 10 - Validation, tests, and run scripts
10.1 Add targeted unit tests for FedAvg math correctness, secure-agg transforms, anomaly detection thresholds, and personalization blending.
10.2 Add integration test for 2-client (bank_a/bank_b) 1-3 round federated run with isolation assertions.
10.3 Add a runnable example script (3-round FL) under scripts/ and document the command in README or module docstring.
10.4 Validate reproducibility by rerunning with same seed and comparing key round metrics/checkpoint hashes (allowing expected noise variation when secure-agg noise is enabled).

**Parallelism and dependencies**
1. Can run in parallel after Phase 1 scaffold: Phase 5 (secure aggregation), Phase 7 (personalization), Phase 8 (security).
2. Must complete before round runner finalization: Phase 2 and Phase 3.
3. Phase 6 depends on completed round artifacts from Phase 4 and threshold policy decisions.
4. Phase 9 should be done before final integration test in Phase 10.

**Relevant files**
- src/app/agents/biometric/mouse_authentication/local_client.py — Existing FL-ready local_train/local_validate/local_test adapters to reuse.
- src/app/agents/biometric/mouse_authentication/metrics.py — Existing EER and FAR/FRR primitives to wrap for per-round evaluation.
- src/app/agents/biometric/mouse_authentication/paths.py — Existing bank normalization and isolation-aware path resolution to enforce strict bank boundaries.
- src/app/agents/biometric/mouse_authentication/federated_split.py — Existing no-overlap user split and exclusivity checks to preserve.
- src/app/agents/biometric/mouse_authentication/bilstm_cnn_train.py — Add federated_mode return path while preserving current standalone flow.
- src/app/agents/biometric/mouse_authentication/siamese_tcn_train.py — Add federated_mode return path and preserve reference_embedding behavior.
- src/app/agents/federated_learning/tabular/flwr_bridge.py — Reuse weighted aggregation and strategy-extension patterns.
- src/app/agents/federated_learning/tabular/simulation.py — Reuse per-round orchestration and metrics persistence patterns.
- pyproject.toml — Add new FL CLI script entrypoint.

**New modules to create**
- src/app/agents/federated_learning/biometric/fedavg_server.py
- src/app/agents/federated_learning/biometric/fl_client.py
- src/app/agents/federated_learning/biometric/fl_trainer.py
- src/app/agents/federated_learning/biometric/secure_aggregation.py
- src/app/agents/federated_learning/biometric/evaluation.py
- src/app/agents/federated_learning/biometric/personalization.py
- src/app/agents/federated_learning/biometric/security.py
- src/app/agents/federated_learning/biometric/__init__.py
- scripts/run_biometric_fl.ps1 (example 3-round run)

**Verification**
1. Unit test FedAvg with synthetic tensors and known sample-count weights to verify exact aggregated tensor values.
2. Unit test secure aggregation clip+noise and noise-only modes; verify norm cap and deterministic noise under fixed seed.
3. Unit test anomalous update detector with benign vs maliciously scaled updates.
4. Integration run for 3 rounds with bank_a and bank_b; verify per-round folder structure and required files (metrics.json, model.pt, thresholds.json) for each bank and global.
5. Assert no cross-bank data access by checking each client only loads paths resolved from its own bank_name.
6. Validate per-round metrics schema includes accuracy, precision, recall, f1, roc_auc, eer, far, frr.
7. Validate frozen-threshold policy by ensuring round r evaluation uses thresholds persisted for round r (not recalibrated during test call).
8. Confirm legacy commands train-biometric-bilstm-cnn and train-biometric-siamese-tcn still work unchanged when federated_mode is false.

**Decisions**
- Module location: src/app/agents/federated_learning/biometric.
- Model scope: support both bilstm_cnn and siamese_tcn in federated rounds now.
- Secure aggregation default: clipping plus Gaussian noise, with noise-only optional.
- Attack simulation policy: disabled by default, opt-in via flags.
- Execution entrypoint: add pyproject script.
- Included scope: simulation-style cross-silo FL architecture in-process with strict bank isolation.
- Excluded scope: production cryptography/protocol-grade secure aggregation and distributed network deployment.

**Further Considerations**
1. Threshold policy recommendation: calibrate thresholds on each bank validation set every round, freeze them for that round test evaluation, and persist to round-local thresholds.json.
2. Personalization timing recommendation: run personalization after each global aggregation but keep a separate personalized model artifact so global progression remains comparable.
3. Debug mode recommendation: include compact per-round convergence log (global loss proxy, per-bank metric deltas, accepted/rejected updates) to diagnose instability quickly.
