# Novelty Experiment Implementation

## Scope
- Implement only: independent temporal anomaly scoring, bank personalisation, and uncertainty-aware repeated-seed evaluation.
- Keep Siamese-derived anomaly and independent anomaly variants separate and explicitly labelled.
- Preserve random server initialisation as the primary experiment baseline.

## Modules
- `src/app/agents/federated_learning/biometric/anomaly.py`
- `src/app/agents/federated_learning/biometric/personalization.py`
- `src/app/agents/federated_learning/biometric/uncertainty.py`
- `src/app/agents/federated_learning/biometric/novelty_experiment.py`
- `src/app/agents/federated_learning/biometric/matched_inference.py`
- `tests/unit/test_novelty_components.py`

## Artifact and evaluation rules
- Independent anomaly models train only on genuine bank-local genuine sessions.
- Anomaly thresholds are fitted on validation genuine sessions only.
- Global/public summaries contain aggregate metrics and intervals, not thresholds, profiles, raw IDs or feature scalers.
- Personalisation conditions are global, fixed blend, fixed fine-tuning and optional adaptive blend.
- Adaptive alpha selection uses bank-validation metrics only.
- Paired-session bootstrap intervals use identical session indices, report excluded single-class replicates and calculate the point estimate from the full sample. Seed percentiles are empirical spread, not confidence intervals; one seed has no estimated spread.
- `fit_bank_anomaly` saves a separate autoencoder, local training scalers and validation threshold directly under a bank directory, refuses overwrite, and never saves them in the global directory.
- A novelty manifest describes a planned experiment and is not evidence that runs were completed.
- `python -m app.agents.federated_learning.biometric.matched_evaluation` defaults to validation-only matched global, blend and finetune evaluation; `--anomaly-root` enables the independent anomaly and quality policy ablations and writes model/calibration artifacts under bank-private directories. Final-test scoring requires `--final-test` and a source run that did not score test each round.
- `python -m app.agents.federated_learning.biometric.matched_summary` requires at least three explicitly matched seeds and verifies each source global-checkpoint SHA-256, consistent run configuration, targets and split. It emits aggregate metrics, empirical seed spread and per-seed paired bootstrap intervals only. This does not verify a dataset hash or establish an untouched test.
- `matched_inference.py` scores the selected session against the recorded target and each bank-private condition, validates the source checkpoint and bank-local calibration, and derives the same three policy recommendations as matched evaluation. New private models and anomaly artifacts carry provenance and the validation quality cutoff; legacy Phase 1 artifacts lack complete provenance, so the UI explicitly warns and reconstructs the quality cutoff from bank validation data. No dataset hash is available.
- The Experimental evidence view recomputes aggregate summaries from explicitly selected per-seed run roots and public matched result JSONs, validating source hashes and seeds; it does not read or publish bank-private artifacts. Seed spreads are descriptive, paired intervals are conditional, and cross-architecture session matching remains unverified.
- Six one-round, one-local-epoch validation-only smoke runs (two architectures, seeds 42/43/44, fixed split seed 42) and their matched analyses are under `outputs/biometric_novelty_phase1_smoke_results_v2/`; bank-private models are under `outputs/biometric_novelty_phase1_smoke_private_v2/`. They test the pipeline, not final thesis performance; threshold selection and metrics share the validation split.
- The corrected source protocol does not establish unseen-impostor generalisation.

## Command
Create a novelty experiment manifest with:

```powershell
summarize-biometric-novelty --architecture siamese_tcn --model-seeds 42,43,44 --split-seeds 42 --personalisation global,blend,finetune --output outputs/biometric_novelty_comparison/manifest.json
```
