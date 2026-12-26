# Project Memory Index

Read this file first for every task.

## Memory Notes
- .github/memory/plan.md
- .github/memory/fl-architecture-audit.md
- .github/memory/metrics-exploration-findings.md
- .github/memory/mouse-dynamics-pipeline-analysis.md
- .github/memory/dependency-resolution-notes.md
- .github/memory/streamlit-fl-security-monitoring-dashboard.md
- .github/memory/http-fl-api.md
- .github/memory/biometric-transfer-ui.md
- .github/memory/biometric-dashboard.md
- .github/memory/novelty-experiment.md
- .github/memory/thesis-dissertation.md
- .github/memory/demo-two-bank.md

## Instruction
Always review relevant memory notes above before implementing changes.

## Current Project Convention
- Biometric FL experiments start from random initialization by default.
- Both banks receive the same server-created initial model; Bank A's or Bank B's private checkpoint must not be used as the federation's initial model.
- Public-data transfer learning may be added later as a separately labeled comparison.
- Pretrained initialization requires an explicit checkpoint path; the trainer must not silently reuse an older checkpoint.
- Random and pretrained runs use distinct output roots and record `initialization_type` for UI comparison.
- The Biometric Test Center reports raw score and calibrated confidence separately; legacy artifacts fall back to identity confidence.
- The Test Center's four-way recommendation is demo-only and separate from the existing raw-score biometric policy; confidence bands and simulated quality/MFA inputs do not enforce access. Its historical round-3 bands are tailored to inspected examples, not validated.
- On-demand biometric Kernel SHAP explains calibrated confidence by masking whole feature channels against local genuine-training channel means; it is approximate and non-causal, and does not explain policy overrides.
- Local biometric enrollment and anomaly profiles use genuine training sessions only. Bank thresholds stay under bank-scoped artifacts; global checkpoints and policy comparison summaries must not serialize those thresholds, profiles, or raw session identifiers.
- Policy comparisons use the same trained model and held-out sessions for similarity-only, similarity-plus-anomaly, full three-signal, and override-ablation conditions. Outlier metrics require independent labels; never substitute legality metadata.
- For the current mouse source data, all four non-target source-test identities per bank also occur in source training. Use the held-out validation split to keep calibration and final-test impostor identities disjoint, but do not claim unseen-impostor generalization.
- Standalone BiLSTM-CNN and Siamese-TCN trainers support `--heldout-validation-fraction 0.2` for the current dataset; strict unseen-impostor splitting remains their default.
- Simulated aggregation must preserve BatchNorm running-variance buffers from noise so aggregation cannot create negative variance or non-finite embeddings.
- Siamese epoch selection uses a genuine training-session reference, never validation-session enrollment; standalone F1 calibration remains default and optional FAR constraints use validation only.
- Biometric Test Center and policy evaluation resolve the latest completed round from the run summary, not stale higher-numbered directories; missing recorded artifacts are errors.
- New federated threshold artifacts keep bank-training feature scalers bank-local; runtime uses the same scaler, valid-length padding and clipping as calibration. Legacy runs retain prior scoring with an explicit mismatch warning.
- Federated `update_clip_noise` is an opt-in comparison that clips/noises trainable parameter deltas and averages buffers separately; `clip_noise` remains the default. Optional `--max-validation-far` and `--split-seed` support validation-only matched comparisons.
- Novelty implementation is constrained to three additions: a bank-local independent temporal-anomaly model, bank-personalisation conditions, and repeated-seed/paired-bootstrap uncertainty reporting.
- Independent anomaly and uncertainty modules live under `src/app/agents/federated_learning/biometric/anomaly.py`, `personalization.py`, `uncertainty.py`, and `novelty_experiment.py`; public summaries exclude bank-private thresholds and profiles.
- Independent anomaly models use genuine bank-local training sessions and genuine validation-only calibration; paired-session bootstrap intervals condition on both classes and report excluded replicates. Seed percentiles describe observed spread, not confidence intervals.
- Matched biometric novelty evaluation calibrates each global, blended and fine-tuned model on bank validation data; private model, scaler, threshold and anomaly artifacts remain under separate bank directories, and public results contain aggregates only.
- The Test Center's Novelty comparison uses explicitly selected source, matched-result and bank-private artifacts for one bank/target/session; changing model or policy retains the selected session. Its independent anomaly score is reconstruction error, not probability, and actions are demo-only.
- New matched private artifacts record source-checkpoint, bank, target, split, scaler and model-state provenance plus the validation quality cutoff. Legacy artifacts lack complete provenance and the UI must warn; no artifact verifies dataset identity.
- The dedicated Federated Learning Outputs workspace includes Experimental evidence from explicit per-seed source runs and matched public results. It distinguishes empirical seed spread from paired-session bootstrap intervals; cross-architecture session matching cannot be verified without dataset hashes.
- The Test Center's opt-in Presentation mode reuses matched comparison scoring, offers deterministic bank-local training examples, and reports file presence, scored calibration, validated seed-set completeness and recorded evaluation split without implying generalisation.

## Documentation Synchronization Convention
- Flow-changing features must update `instruction_buometric.html`, `execution_instructions.html`, and `execution_instructions.md` together.
- Keep commands, paths, defaults, output structures, and verification steps synchronized across the three guides.
- Update this memory index and the relevant linked note under `.github/memory/` when a project convention changes.
- Validate HTML parsing and guide content before completing the task; explain any intentionally unchanged guide.

## How to Update Memory
Use this process whenever new project knowledge appears.

1. Update this index file first
- Add new memory note paths under Memory Notes.
- Keep entries concise and remove outdated references.

2. Capture changes in the right note
- Architecture and system behavior: update `.github/memory/fl-architecture-audit.md`.
- Experiment and metrics findings: update `.github/memory/metrics-exploration-findings.md`.
- Pipeline-specific behavior: update the corresponding pipeline note.
- UI/dashboard updates: add or update a dedicated UI memory note.

3. Keep notes actionable
- Record what changed, why it changed, and where it was implemented.
- Include key commands, output paths, and verification outcomes.
- Prefer short bullets over long paragraphs.

4. Verify consistency
- Confirm every note referenced here exists.
- Ensure no duplicate or conflicting guidance across notes.
- If a convention changed, update both this index and the affected note in the same task.
