# Metrics Code Exploration - Findings

## 2026-11 Update (Federated FRR controls)
- Federated `--max-validation-far` optionally maximizes recall under a validation FAR cap; omitted means the existing F1 search. A cap can produce a reject-all threshold above 1 and never guarantees test FAR.
- Federated `--split-seed` decouples split and model/pair randomness for validation-only comparisons. Repeated seeds still do not establish unseen-impostor generalization; the existing test was previously inspected.
## 2026-11 Update (Siamese validation and training controls)
- Siamese checkpoint selection scores validation sessions against an epoch-specific genuine training-session reference, matching final enrollment; positive and negative training pairs refresh each epoch without losing simulated label poisoning.
- Standalone Siamese calibration searches all score thresholds for maximum F1 by default. `--max-validation-far` optionally maximizes validation recall under a FAR cap, including reject-all thresholds when necessary; test FAR is not guaranteed. Validation FAR/FRR and training diagnostics are persisted, and standalone Siamese inference preserves score and threshold precision.
- Standalone `--skip-test-evaluation` stores null final/test metrics and skips test scoring; use `--split-seed` to hold the split fixed across `--random-seed` values and unique output paths to avoid overwriting runs. The previous observed test set is not a fresh final test.
- `--contrastive-margin` is honored by Siamese loss, including the federated weighted loss. These changes do not guarantee higher F1; collect more genuine sessions and validate across seeds with an untouched final test.

## Summary
Comprehensive analysis of evaluation metrics, thresholding, and test-time evaluation APIs across the codebase.

## 2026-09 Numerical Stability Update
- NaN probabilities were previously able to reach `roc_curve` during BiLSTM-CNN federated round calibration.
- The trainer now clips local gradients and checks finite logits/losses/probabilities before metric computation.
- Federated aggregation now rejects non-finite model tensors before evaluation.
- Feature preprocessing now sanitizes NaN/Inf values and bounds normalized features to `[-10, 10]` before BiLSTM inference.
- Secure aggregation noise is restricted to floating-point tensors; integer BatchNorm counters are preserved.

## Key Files & Symbols

### Biometric Metrics (Mouse Authentication)
- **[src/app/agents/biometric/mouse_authentication/metrics.py](src/app/agents/biometric/mouse_authentication/metrics.py)** - Core metrics module
  - `AuthenticationMetrics` - dataclass with: accuracy, precision, recall, f1, eer, eer_threshold
  - `OperatingPointMetrics` - threshold, far, frr
  - `RocDetCurve` - thresholds, fpr, tpr, fnr (ROC/DET curves)
  - `compute_authentication_metrics()` - main function
  - `compute_classification_metrics()` - accuracy/precision/recall/f1 at threshold
  - `compute_equal_error_rate()` - EER + threshold
  - `compute_operating_point_metrics()` - FAR/FRR at threshold
  - `compute_roc_det_curve()` - ROC and DET curves

### Biometric Trainers
- **[src/app/agents/biometric/mouse_authentication/bilstm_cnn_trainer.py](src/app/agents/biometric/mouse_authentication/bilstm_cnn_trainer.py)**
  - `MouseAuthenticationTrainer` class
  - `EpochMetrics` dataclass: loss, accuracy, precision, recall, f1, eer, eer_threshold
  - Methods: `fit()`, `evaluate()`, `calibrate_decision_threshold()`, `collect_evaluation_outputs()`
  - Thresholding: `_select_decision_threshold()` optimizes F1 at validation

- **[src/app/agents/biometric/mouse_authentication/tcn_siamese_trainer.py](src/app/agents/biometric/mouse_authentication/tcn_siamese_trainer.py)**
  - `SiameseTCNTrainer` class
  - Same `EpochMetrics` dataclass
  - Methods: `fit()`, `evaluate()`, `calibrate_decision_threshold()`, `compute_reference_embedding()`
  - Thresholding: `_select_decision_threshold()` - F1-optimized with precision/recall tiebreaker
  - Contrastive embedding-based: uses reference embedding + cosine distance

### JSON Metrics Writes (Per-Bank, Per-User)
- **[src/app/agents/biometric/mouse_authentication/bilstm_cnn_train.py](src/app/agents/biometric/mouse_authentication/bilstm_cnn_train.py)**
  - Line ~575: `_save_metrics_json()` writes to `metrics_path`
  - Structure: model_type, bank_name, target_user_id, configs, history (train/val), final metrics, biometric_analysis

- **[src/app/agents/biometric/mouse_authentication/siamese_tcn_train.py](src/app/agents/biometric/mouse_authentication/siamese_tcn_train.py)**
  - Line ~593: Same pattern as bilstm_cnn_train

- **[src/app/agents/federated_learning/tabular/simulation.py](src/app/agents/federated_learning/tabular/simulation.py)**
  - Line 301: `vertical_partition_map.json`
  - Line 304: `shap_summary.json`
  - Line 322: `federated_metrics.json` - includes round history + final metrics

- **[src/app/agents/graph_fraud/temporal_gnn/train.py](src/app/agents/graph_fraud/temporal_gnn/train.py)**
  - Line 128, 135: Writes test results to metrics JSON

### Fraud Detection (Graph/Temporal GNN)
- **[src/app/agents/graph_fraud/temporal_gnn/trainer.py](src/app/agents/graph_fraud/temporal_gnn/trainer.py)**
  - `EpochResult` dataclass: loss, auc_pr
  - Metrics: loss + AUC-PR (average precision)
  - `_evaluate_split()` - evaluates on train/val/test masks
  - `_safe_auc_pr()` - handles edge cases

- **[src/app/agents/graph_fraud/temporal_gnn/train.py](src/app/agents/graph_fraud/temporal_gnn/train.py)**
  - Metrics written per dataset (IEEE-CIS, PaySim)
  - Final metrics: history, train/val/test splits with loss + auc_pr

### Tabular Fraud (Federated)
- **[src/app/agents/federated_learning/tabular/model.py](src/app/agents/federated_learning/tabular/model.py)**
  - Line 126: `evaluate_model()` returns: loss, auc_pr, accuracy
  - Uses BCEWithLogitsLoss + pos_weight for class imbalance
  - Threshold hardcoded to 0.5 for accuracy calculation

- **[src/app/agents/federated_learning/tabular/simulation.py](src/app/agents/federated_learning/tabular/simulation.py)**
  - Line 245-247: evaluate_fn returns loss + {auc_pr, accuracy, loss}
  - Per-round metrics stored in `history` (via Flower strategy)
  - Global model evaluation post-simulation

## Missing Metrics
1. **No per-round ROC-AUC** for fraud detection (only AUC-PR)
2. **No precision/recall** for fraud detection modules
3. **No F1 score** in federated tabular module
4. **No FAR/FRR** for federated scenarios (only biometric)
5. **No per-bank per-round evaluation** during federated learning (only global)

## Thresholding Implementation
- **Biometric**: `_select_decision_threshold()` in tcn_siamese_trainer.py & bilstm_cnn_trainer.py
  - Siamese searches every distinct score; F1 is the default, with optional validation-FAR-constrained recall.
  - BiLSTM-CNN searches up to 200 threshold candidates or a linspace and maximizes F1.
  - Decision threshold persists in training config
  - Separate EER threshold computed independently

- **Fraud Detection**: Hardcoded 0.5 for accuracy; no per-round threshold tuning
- **No frozen-threshold evaluation API** for per-round metrics with calibrated threshold

## Test-Time Evaluation APIs
- `calibrate_decision_threshold(calibration_loader)` - Biometric only
- `evaluate(data_loader)` - Returns EpochMetrics (biometric) or test results
- `collect_evaluation_outputs(data_loader)` - Returns (labels, probabilities/scores)
- `predict_probabilities(data_loader)` - Raw predictions for fraud
- No explicit per-bank evaluation loop in federated learning

## Potential Blockers for Per-Round Frozen-Threshold
1. **No per-round evaluation callback** in Flower simulation (only final eval)
2. **Thresholds calibrated post-training**, not frozen during rounds
3. **No mechanism to store/retrieve calibrated thresholds** per round
4. **Federated learning metrics global only** - no per-client final metrics
5. **No evaluation API** that takes frozen threshold as parameter
6. **History stored per-epoch not per-round** in biometric trainers

## 2026-11 Update (Biometric policy evaluation)
- Added `app.agents.federated_learning.biometric.policy_experiment` and the `evaluate-biometric-policy` entry point to compare similarity-only, similarity-plus-local-anomaly, full three-signal, and high-similarity override conditions.
- Policy FAR/FRR, precision, recall, F1, accuracy, raw-similarity EER/ROC-AUC, review rate, and coverage are reported per bank and combined. Metrics include 500-replicate paired-session bootstrap intervals and paired deltas versus similarity-only.
- Thresholds are validation-derived; local anomaly baselines use genuine training-session embeddings only. The comparison JSON is an allowlisted aggregate artifact and excludes raw sessions, identifiers, profiles, and thresholds.
- Current two-bank data has no independent `is_outlier` labels. Outlier precision/recall are unavailable; legality metadata is not used as a substitute.
- Historical 339-session comparison metrics were recorded, but a later split audit found duplicated target-user illegal test sessions in the impostor cohort. The artifact is superseded; do not cite its policy deltas or review rate.
- Secure aggregation does not add simulated noise to BatchNorm `running_var` buffers; this avoids negative variances and NaN embeddings.

## 2026-11 Update (Held-out split audit and corrected training protocol)
- The previous 339-session artifact at `outputs/biometric_policy_evaluation/policy_comparison.json` is marked `superseded`; the legacy selector included target-user illegal test sessions again as “unseen impostors,” duplicating examples. Do not cite its metrics.
- The source data has four non-target test identities per bank, and every one also appears in source training. The corrected policy protocol keeps target-user sessions session-disjoint and assigns each non-target source-test identity wholly to validation/calibration or final test; it does not provide train-to-test identity-disjoint generalization.
- Use `--heldout-validation-fraction 0.2` to allocate source-test target sessions and non-target impostor identities between calibration and final test. Overall session proportions can differ from 20% / 80% because identities are assigned as whole groups. Calibrate bank-local quality cutoffs on validation with `--quality-review-rate 0.1`; inspect the final-test review rate without retuning.
- Hyperparameter comparisons use `--skip-test-evaluation`, a maximum of 20 local epochs, validation-EER patience 3, and best-checkpoint restoration. Select learning rate/weight decay by mean per-bank validation EER only, then evaluate the final model once.
- A read-only raw-count audit of the corrected split yielded 211/173 validation sessions and 465/502 final-test sessions for Bank A/Bank B. Validation review rates are about 10.4%; projected final-test quality-review rates are 8.4% and 11.6%, respectively. These are quality-routing rates, not authentication metrics, and should be confirmed by the fresh evaluator.
- Corrected manual run paths are `outputs/biometric_policy_source_corrected` and `outputs/biometric_policy_evaluation_corrected`. Fresh policy metrics remain pending the user's manual run.
