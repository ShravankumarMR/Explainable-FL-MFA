# Proposed M.Tech project scope

## Suggested title

**Independent Anomaly-Aware, Personalised Federated Mouse-Dynamics Authentication with Uncertainty Estimation**

The project investigates how two banks can collaboratively train mouse-behaviour authentication models, compare two neural networks, and add independent behavioural anomaly scoring, bank-level personalisation, and uncertainty-aware evaluation to authentication and MFA routing.

## 1. Scope and objectives

| Objective | Proposed scope |
|---|---|
| Federated authentication | Two-bank, in-process FL simulation; raw mouse sessions remain bank-local. |
| Network comparison | Compare **Siamese-TCN** and **BiLSTM-CNN** under matched experimental conditions. |
| Independent anomaly detection | Add a separate temporal reconstruction or deviation model that does not reuse the Siamese authentication embedding. |
| Bank personalisation | Compare global federation with bank-personalised models while retaining a shared global checkpoint. |
| Uncertainty-aware evaluation | Report seed, split, bootstrap, threshold, and paired-model uncertainty rather than point estimates alone. |
| Risk routing | Combine authentication, independent anomaly, and quality signals to recommend MFA or review. |
| Demonstration | Use the existing dashboard to present the selected model, authentication score, anomaly result and recommended action. |

This compares **complete authentication and adaptation approaches**, not only TCN versus BiLSTM: Siamese-TCN learns embeddings using pairs, whereas BiLSTM-CNN performs binary classification.

## 2. Current setup versus required work

| Area | Already available | Work required |
|---|---|---|
| Networks and FL | Both architectures are supported by the [federated trainer](src/app/agents/federated_learning/biometric/fl_trainer.py). | Run matched, repeated-seed experiments with identical data and FL settings. |
| Risk policy | Similarity, anomaly and quality policy variants exist in [policy.py](src/app/agents/federated_learning/biometric/policy.py). | Replace Siamese-derived anomaly dependence with an independently trained anomaly channel and compare fused policies. |
| Personalisation | Blend and fine-tuning hooks exist in [personalization.py](src/app/agents/federated_learning/biometric/personalization.py). | Evaluate global, blended, fine-tuned and adaptive-personalisation conditions against matched bank test sessions. |
| Uncertainty | Bootstrap support is partly present in policy evaluation. | Extend uncertainty reporting across split/model seeds, thresholds and paired model comparisons. |
| Final evaluation | Validation-only training and frozen threshold artifacts are available. | Add a common final-checkpoint evaluator for **both models** and both banks. |
| Dashboard | The [Biometric Test Center](src/app/ui/biometric_fl_page.py) supports both architectures. | Present global versus personalised model selection and uncertainty where a completed artifact supports it. |

**Independent-anomaly limitation:** for the existing Siamese-TCN implementation, similarity and the current anomaly distance both come from the same embedding. They must not be described as independent detectors. The implementation scope replaces or adds a separately trained anomaly signal and requires it to remain bank-local.

## 3. Experimental plan

### A. Network comparison - required

- Use the same bank targets, data splits, preprocessing and FL settings.
- Start each federation from a randomly initialized server model; both banks receive that model at round 1.
- Run at least three model seeds with the split seed fixed.
- Repeat the split seed sensitivity study separately from model-seed comparisons.
- Select settings and thresholds using validation data only.
- Evaluate the selected checkpoints on the same final-test sessions.
- Report **EER, FAR, FRR, F1 and ROC-AUC** per bank, plus mean and uncertainty interval, training time and model size.

### B. Independent anomaly contribution - required

Train and evaluate a bank-local temporal anomaly model using only genuine training sessions:

1. Use reconstruction error or temporal latent deviation as an anomaly score.
2. Fit the anomaly threshold on validation genuine sessions only.
3. Keep the anomaly model, thresholds and enrolment profiles out of global shared artifacts.
4. Use the same test sessions to compare authentication-only, authentication-plus-independent-anomaly, and full routing variants.

Report FAR, FRR, MFA/review rates and coverage. The anomaly result may be evaluated operationally; it must not be called attack detection unless independent anomaly labels are available.

### C. Personalisation contribution - required

Compare the following conditions using matched model architecture, bank, split seed, target user and final-test sessions:

1. Shared FedAvg global model.
2. Fixed blend of global and bank-local weights.
3. Fixed post-round or final-round local fine-tuning.
4. Optional adaptive blend selected by bank-validation uncertainty or validation performance.

Report each condition's bank-local EER, FAR, FRR, F1 and ROC-AUC. Shared and personalised artifacts must remain separately identifiable.

### D. Uncertainty-aware evaluation - required

Add a consistent uncertainty report:

- Repeat fixed-design experiments over at least three model seeds.
- Use 500-session bootstrap replicates for session-level intervals.
- Compare conditions with paired bootstrap differences on the same test sessions.
- Report threshold sensitivity or threshold uncertainty instead of a threshold-free claim alone.
- Use seed-level median and 95% interval summaries for the global, personalised and anomaly-policy comparisons.

Do not represent the uncertainty interval as statistical proof of unseen-user generalisation.

## 4. Recommended implementation order

1. **Verify and freeze the dataset splits**, target users and bank-local artifacts.
2. **Implement and test an independent temporal anomaly model** for each bank.
3. **Implement and test matched personalisation conditions** with a common final-checkpoint evaluator.
4. **Add repeated-seed, paired-bootstrap and threshold-uncertainty reporting**.
5. **Run validation-only model and threshold selection**, freeze choices, then evaluate untouched final-test sessions once.
6. **Prepare the dashboard, result tables and thesis**, clearly separating raw score, calibrated confidence, anomaly, quality and uncertainty.
7. Synchronize execution guides and project memory when workflow or output structures change.

## 5. Boundaries for the thesis

- The FL setup is a **simulation**, not production distributed banking infrastructure.
- Clipping/noise simulation is not proof of cryptographic privacy or differential privacy.
- MFA, block and review actions are **recommendations in the demo**, not enforced controls.
- Independent anomaly profiles are experimental operational signals, not independently verified attack detectors.
- Personalised checkpoints are bank-specific adaptations; they must not be silently substituted for the shared global checkpoint.
- Uncertainty estimates measure seed and held-out-session variation within the available protocol. They do not establish unseen-impostor or future-user generalisation.
- The repository also contains fraud-detection components, but keep them **outside the core biometric comparison** unless the supervisor requires an integrated fraud experiment.

**Expected contribution:** a reproducible comparison of two federated biometric approaches enhanced by (1) an independent temporal behavioural-anomaly signal, (2) matched bank personalisation, and (3) uncertainty-aware seed/bootstrap/policy evaluation. The contribution is not based solely on claiming federated learning, Siamese networks or SHAP as novel.
