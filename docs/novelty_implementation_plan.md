# Novelty Implementation Plan

## Goal

Implement and evaluate only three additions:

1. An independent bank-local behavioural anomaly signal.
2. Bank-personalised federation compared against a shared global model.
3. Uncertainty-aware repeated-seed and paired-session evaluation.

The existing Siamese-TCN-derived similarity and anomaly values must not be reused as separate contributions. The new anomaly signal must have an independent model, bank-local training, and validation-only thresholding.

## Phase 1: Freeze the experimental protocol

### Work

- Define the architecture matrix: Siamese-TCN and BiLSTM-CNN.
- Define fixed target users, bank data paths, split seed and model seeds.
- Use random server initialisation for the primary federation.
- Calibrate thresholds on validation data only.
- Reserve one final-test split for the final comparison and do not retune against it.
- Preserve the documented limitation that source-test impostor identities may also occur in training.

### Add

- A typed experiment configuration containing:
  - architecture
  - split seed
  - model seed
  - federation rounds
  - local epochs
  - held-out validation fraction
  - anomaly configuration
  - personalisation condition
- A manifest that records completed checkpoints, resolved seed, test-session protocol and artifact paths.

### Verify

- Every run is reproducible from its manifest.
- Validation and test identities/sessions follow the current corrected protocol.
- No target-user duplication or cross-bank session leakage is introduced.

## Phase 2: Independent temporal anomaly model

### Model choice

Use a bank-local temporal autoencoder or sequence reconstruction model over mouse timing and movement features. It must be trained only on genuine training sessions for the target bank/user.

### Required components

- `src/app/agents/federated_learning/biometric/anomaly.py`
  - sequence autoencoder or temporal deviation model
  - training and reconstruction/latent anomaly functions
  - validation-only threshold fitting
  - finite-value and shape guards
- Bank-local anomaly checkpoint and threshold under the bank round directory.
- Aggregate experiment metadata only; do not export raw profiles, sessions or thresholds into global/public summaries.

### Threshold and score

- Train on genuine bank-local training sequences.
- Score reconstruction error or a separately defined temporal latent distance.
- Fit threshold using validation genuine sessions and a preregistered high-quantile or MAD rule.
- Do not use test sessions to choose the threshold.
- Mark calibration mode and sample count in the bank-local artifact.

### Policy integration

Extend `policy.py` with a variant that consumes:

- authentication similarity or probability,
- independent anomaly score,
- session quality.

Keep the existing Siamese-derived anomaly variant available as a labelled legacy/baseline condition, but do not combine it in the main novelty claim.

### Required comparisons

For both architectures:

- authentication only;
- authentication plus independent anomaly;
- authentication plus independent anomaly plus quality.

For Siamese-TCN, the independent and legacy variants must be separate result keys.

### Verify

- Unit tests for score shape, finite/non-negative values, threshold fitting and policy routing.
- Integration test showing bank A and bank B have separate anomaly artifacts.
- Assert no anomaly model or profile is written to global checkpoints or public policy summaries.
- Verify that changing the Siamese embedding cannot change the independent anomaly score.

## Phase 3: Bank personalisation

### Conditions

Implement and compare:

1. `global` - shared FedAvg checkpoint, no bank adaptation.
2. `blend` - fixed bank-local/global interpolation.
3. `finetune` - bank-local fine-tuning from the shared checkpoint.
4. `adaptive` - optional validation-selected blend or fine-tuning strength.

Reuse `personalization.py` rather than creating duplicate paths.

### Experiment controls

- Run one shared global federation first.
- Generate all personalisation conditions from the same completed global run and unchanged test sessions.
- Keep personalisation alpha or epochs selected on validation only.
- Store personalised checkpoints separately by bank and round.
- Preserve the original global checkpoint as the federation reference.

### Metrics

Report, per bank and condition:

- EER, FAR, FRR, F1, ROC-AUC;
- calibration confidence;
- training time and model size;
- validation selection information;
- final-test metrics.

### Required comparison

- Global versus fixed blend.
- Global versus fixed fine-tuning.
- Fixed versus adaptive personalisation.
- Global versus personalised policy routing.

### Verify

- Unit tests for blending and fine-tuning weight isolation.
- Integration test proving a personalised Bank A checkpoint does not modify the shared global or Bank B checkpoint.
- Recreate the same test session bundle for every condition.
- Assert threshold, scaler and anomaly configuration remain bank-local.

## Phase 4: Uncertainty-aware evaluation

### Data to add

Create a result schema for:

- model seed;
- split seed;
- bank;
- architecture;
- personalisation condition;
- independent-anomaly variant;
- per-metric point estimate;
- 95% bootstrap interval;
- paired bootstrap interval;
- threshold sensitivity.

### Analysis

- Run at least three model seeds for each required condition.
- Keep the primary split seed fixed across model seeds.
- Run separate split sensitivity checks over configured split seeds.
- Use 500 paired-session bootstrap replicates where sample size permits.
- Report seed median and 95% intervals.
- Compare conditions using paired deltas on identical sessions.
- Do not compare independently resampled point estimates as if they were paired.

### Metrics

At minimum:

- EER, FAR, FRR, F1, ROC-AUC;
- MFA/review rate and coverage;
- paired delta versus global or authentication-only baseline;
- interval lower bound, point estimate and interval upper bound;
- seed count and split count.

### Verify

- Repeated paired-session samples remain bounded and deterministic.
- Bootstrap interval generation handles all-genuine or all-impostor bootstrap failures.
- Seed aggregation is complete, with no silently missing seeds.
- Paired differences use exactly the same session indices.
- Missing run artifacts cause an error rather than fallback metrics.

## Phase 5: End-to-end validation

### Test matrix

Minimum experimental matrix:

| Architecture | Personalisation | Independent anomaly | Seeds |
|---|---|---:|---:|
| Siamese-TCN | global, blend, finetune | yes | at least 3 |
| BiLSTM-CNN | global, blend, finetune | yes | at least 3 |

Adaptive personalisation can be added after the fixed conditions pass.

### Required output structure

Use distinct roots for experiment conditions, for example:

- `outputs/biometric_fl_<architecture>_<personalisation>_seed_<n>`
- `outputs/biometric_anomaly_<bank>_<seed>`
- `outputs/biometric_novelty_comparison`

Do not overwrite a completed run when rerunning another seed or condition.

### Required public summary

The comparison summary must contain aggregate metrics and intervals only. It must not contain:

- threshold values,
- anomaly thresholds,
- enrolment profiles,
- raw feature statistics,
- raw session identifiers,
- bank-private calibration parameters.

### Acceptance criteria

- Both networks run under one final-checkpoint evaluator.
- Independent anomaly scores are verified to come from a separate model and are bank-local.
- Global and personalised checkpoints remain separate.
- Personalisation selection uses validation data only.
- Every required condition has repeated model seeds and paired uncertainty.
- Existing standalone and legacy run behavior remains compatible unless an explicit workflow migration is documented.
- The dashboard clearly distinguishes raw similarity/score, calibrated confidence, independent anomaly and policy action.

## Execution order

1. Data and split freeze.
2. Independent anomaly module and unit tests.
3. Anomaly-policy integration and bank artifact isolation.
4. Personalisation condition integration.
5. Repeated-seed runner and uncertainty summary.
6. Matched experiment runs.
7. Final-test evaluation.
8. Result tables and dashboard updates.
9. Update execution guides and project memory only if commands or output structures change.

## Final thesis framing

The thesis contribution is:

- A validated independent-anomaly extension for federated mouse-dynamics authentication.
- A controlled bank-personalisation comparison.
- A repeated-seed and paired-bootstrap uncertainty methodology for the complete result.

The work must not claim that:

- the in-process federation is production distributed infrastructure;
- clipping/noise provides cryptographic privacy;
- independent anomaly performance proves unknown-attack detection;
- current impostor identities unseen during training are available;
- dashboard MFA recommendations are enforced controls.
