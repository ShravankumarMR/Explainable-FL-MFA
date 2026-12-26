# Explainable-FL-MFA Execution Guide

This guide describes the runnable workflow for this repository. It keeps the two-bank federated setup explicit: Bank A and Bank B receive disjoint data, train locally, and contribute updates to a shared model without sharing raw records.

The project has three related workflows:

- **Mouse dynamics authentication:** biometric training and two-bank cross-silo FL with BiLSTM-CNN or Siamese-TCN.
- **Tabular fraud detection:** Flower-based federated simulation for IEEE-CIS or PaySim.
- **Temporal graph fraud detection:** centralized temporal GNN training and evaluation.

## 0. Setup

Open PowerShell in your cloned repository folder (the folder containing
`pyproject.toml`); run all commands from there. Copy each command block as a
whole; long lines may wrap visually. Windows Python 3.12 is a tested choice.
Install Python and Git first. Internet access is needed for
dependencies and, if applicable, for the authorized data source.

```powershell
if (-not (Test-Path .\pyproject.toml)) { throw "Open PowerShell in the repository root." }; python --version; if (-not (Test-Path .\.venv\Scripts\python.exe)) { python -m venv .venv; if ($LASTEXITCODE -ne 0) { throw "Could not create the virtual environment." } }; $env:Path = "$(Resolve-Path .\.venv\Scripts);$env:Path"; .\.venv\Scripts\python.exe -m pip --version; if ($LASTEXITCODE -ne 0) { .\.venv\Scripts\python.exe -m ensurepip --upgrade }; if ($LASTEXITCODE -ne 0) { throw "Could not install pip in the virtual environment." }; .\.venv\Scripts\python.exe -m pip install -e ".[dev]"; if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
```

The PATH change applies only to this PowerShell window; repeat it in a new
window. It avoids activation-script execution-policy restrictions. The project
declares Python 3.10 or later; dependency compatibility may vary by version.
If `python` is not recognized, install Python and reopen PowerShell. A fresh
install downloads substantial dependencies; allow time and disk space.

## 1. Check source data

The expected raw and processed locations are:

```text
data/raw/IEEE-CIS_FRAUD/
data/raw/paysim/
data/raw/mouse_dynamics_challenge/
data/processed/ieee_cis_fraud/
data/processed/paysim/
data/processed/mouse_dynamics/
```

For the biometric workflow only the mouse data is needed. If it is absent,
restore its tracked DVC target **only if** your organization has provided and
configured an authorized DVC remote and credentials:

```powershell
dvc remote list; dvc pull data\raw\mouse_dynamics_challenge.dvc; if ($LASTEXITCODE -ne 0) { throw "Mouse data restore failed; check DVC access or obtain the dataset." }
```

There is no default remote in the current repository configuration. If one is
not available, obtain the dataset from its authorized source and place
`training_files`, `test_files`, and `public_labels.csv` under
`data\raw\mouse_dynamics_challenge`; ask the dataset owner for access if needed.
Verify them before proceeding:

```powershell
$Raw = "data\raw\mouse_dynamics_challenge"; foreach ($Item in @("training_files", "test_files", "public_labels.csv")) { if (-not (Test-Path (Join-Path $Raw $Item))) { throw "Missing mouse data: $Item" } }
```

The fraud datasets are optional for the biometric workflow and need separate
access. Do not publish credentials or private bank data. ETL, splitting and DVC
restoration can replace existing files; back up existing data before rerunning.

## 2. Prepare mouse-dynamics data

### 2.1 Run the mouse ETL pipeline

```powershell
python -m app.data_engineering.pipelines.mouse_dynamics_pipeline
```

The pipeline writes event-level and session-summary data under `data/processed/mouse_dynamics/`.

`is_illegal` is nullable test-session metadata, not a model input feature. A
null value means unknown, not legal. The biometric loader excludes only
target-user test sessions whose legality is unknown from supervised evaluation;
it retains their behavioral rows for EDA and feature analysis. Non-target users
remain impostors from user identity even when `is_illegal` is null.

The ETL also writes `is_illegal_known`, `label_source`, and `label_status` to
make this distinction auditable. Expected `label_source` values are
`training_default`, `public_labels`, and `missing`; expected `label_status`
values are `legal`, `illegal`, and `unknown`.

### 2.2 Create the two biometric bank partitions

```powershell
split-mouse-banks
```

This creates bank-isolated event data used by the biometric clients. The bank filter must be applied before user/session splitting; do not manually combine the bank files after this step.

### 2.3 Run mouse EDA

`run-mouse-eda` defaults to `--bank global` and only processes one bank per invocation. Run it once per bank to generate all three EDA reports:

```powershell
run-mouse-eda --bank global; run-mouse-eda --bank bank_a; run-mouse-eda --bank bank_b
```

Each invocation writes figures, tables, and the summary report under `outputs/eda/<bank_name>/` (e.g. `outputs/eda/global/`, `outputs/eda/bank_a/`, `outputs/eda/bank_b/`).

### 2.4 First-run novelty smoke workflow

This is the shortest complete path through the three novelty comparisons.
Finish setup, mouse ETL and `split-mouse-banks` first. EDA is optional. The
following examples assume the default bank split, with `user15` in Bank A and
`user12` in Bank B. If your split differs, choose one target present in each
bank and use those same IDs for **every** command below. Verify:

```powershell
$Split = Get-Content data\processed\mouse_dynamics\federated_split_summary.json -Raw | ConvertFrom-Json; if (-not $Split.constraints.exclusive_assignment -or $Split.constraints.user_overlap.Count -ne 0) { throw "Bank users overlap." }; if ("user15" -notin $Split.banks.bank_a.users -or "user12" -notin $Split.banks.bank_b.users) { throw "Choose targets from their respective bank user lists." }; foreach ($Bank in @("bank_a", "bank_b")) { if (-not (Test-Path "data\processed\mouse_dynamics\federated_data\$Bank\mouse_events.csv")) { throw "Missing $Bank events; run split-mouse-banks." } }
```

Train both architectures with model seeds 42, 43 and 44, keeping split seed 42
fixed. Each run uses one round and one local epoch for a **pipeline smoke
test**, not thesis-quality training. It can still take substantial time and
disk space. The evaluator separately calibrates the global, blend and
fine-tuned conditions for each bank and trains a bank-local independent
anomaly model. Do not edit the data or settings between these runs.

The trainer can overwrite artifacts in an existing output root. This block
refuses to start if its root exists; after any failure choose a **new**
`$Root` and rerun the entire block. It does not resume a partial experiment.

```powershell
$Root = "outputs\biometric_novelty_beginner"; if (Test-Path -LiteralPath $Root) { throw "Choose a new output root; this one already exists." }; foreach ($Model in @("siamese_tcn", "bilstm_cnn")) { foreach ($Seed in @(42, 43, 44)) { $Run = "$Root\runs\$Model\seed_$Seed"; $Private = "$Root\private\$Model\seed_$Seed"; $Result = "$Root\results\$Model\seed_$Seed.json"; .\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.fl_trainer --model-type $Model --rounds 1 --local-epochs 1 --random-seed $Seed --split-seed 42 --heldout-validation-fraction 0.2 --bank-a-target-user-id user15 --bank-b-target-user-id user12 --personalization-mode none --skip-test-evaluation --output-root $Run; if ($LASTEXITCODE -ne 0) { throw "Training failed for $Model seed $Seed." }; .\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.matched_evaluation --run-root $Run --bank-a-target-user-id user15 --bank-b-target-user-id user12 --anomaly-root $Private --output $Result; if ($LASTEXITCODE -ne 0) { throw "Matched evaluation failed for $Model seed $Seed." } }; $Pairs = @(); foreach ($Seed in @(42, 43, 44)) { $Pairs += @("--run-root", "$Root\runs\$Model\seed_$Seed", "--result", "$Root\results\$Model\seed_$Seed.json") }; .\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.matched_summary @Pairs --expected-seeds "42,43,44" --output "$Root\results\$Model\summary.json"; if ($LASTEXITCODE -ne 0) { throw "Summary failed for $Model." } }
```

Check `runs\<architecture>\seed_<seed>\federated_run_summary.json`,
`results\<architecture>\seed_<seed>.json` and
`results\<architecture>\summary.json` beneath `$Root`. Model and anomaly
artifacts, scalers and thresholds remain in `private\<architecture>\seed_<seed>\bank_a`
and `bank_b`; do not share or commit those directories. Each public summary
checks the three source checkpoint hashes and excludes bank-private artifacts.
The optional `summarize-biometric-novelty` manifest is only a plan; it does not
train models or generate these results.

### 2.5 View your generated results

Start the dedicated dashboard from the repository root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\app\ui\streamlit_biometric_app.py --server.port 8502 --server.address 127.0.0.1
```

Open `http://127.0.0.1:8502` in a browser. In **Biometric Test Center** >
**Novelty comparison**, choose an architecture and replace its three prefilled
paths with the corresponding seed-42 paths under `$Root`: source
`runs\<architecture>\seed_42`, result `results\<architecture>\seed_42.json`,
and bank-private root `private\<architecture>\seed_42`. Choose a bank and a
session, then **Run / refresh novelty comparison**. Switch model and policy;
the same session remains selected. **Presentation mode** adds a diagram,
training-session demonstration examples and a limitations panel; its evidence
sources must also be set to your three generated pairs.

Under **Federated Learning Outputs** > **Experimental evidence**, replace the
prefilled source and result lists with one matching path per line, in seed
order. Leave the dashboard running, open a second PowerShell window in the
repository root, and print the lists for each architecture. Change `$Model` to
`bilstm_cnn` for the other list. If you chose a
different output root, replace it below with the same root:

```powershell
$Root = "outputs\biometric_novelty_beginner"; $Model = "siamese_tcn"; 42,43,44 | ForEach-Object { "$Root\runs\$Model\seed_$_" }; 42,43,44 | ForEach-Object { "$Root\results\$Model\seed_$_.json" }
```

Copy the first three lines into the source-run field and the next three into
the result field for that architecture; repeat for the other architecture.
Presentation mode uses the same lists under **Presentation evidence sources**.
The prefilled paths refer to optional local smoke artifacts and may not exist in
a fresh clone; missing artifacts are reported as unavailable.

These are validation-only smoke results: threshold selection and reported
metrics use the same validation split. Seed percentiles are descriptive
spread, not confidence intervals. Paired-session intervals hold fitted models
and thresholds fixed, exclude and report single-class replicates, and do not
capture between-identity uncertainty. The dataset has no verified
unseen-impostor test: non-target source-test identities also occur in training,
and test data was previously inspected. Dataset hashes are not recorded, so
identical sessions across architectures cannot be proven. MFA/review are
recommendations, not enforced controls. For a final-test comparison, first
freeze all decisions, use `--final-test` only with a source run that skipped
test evaluation in every round, and write to **new** private and public paths;
the current previously inspected test slice is not fresh independent evidence.
Training time is not recorded, and adaptive comparisons, split sensitivity and
threshold sensitivity are not established by this smoke workflow.

## 3. Prepare fraud data

Run the existing dataset-specific ingestion and feature pipelines before splitting. The exact input files are controlled by the repository pipeline configuration and DVC artifacts.

Create deterministic entity-based Bank A and Bank B partitions for IEEE-CIS and PaySim:

```powershell
split-fraud-banks --dataset all --seed 42
```

Run one dataset only when needed:

```powershell
split-fraud-banks --dataset ieee_cis_fraud --seed 42; split-fraud-banks --dataset paysim --seed 42
```

Outputs are stored at:

```text
data/processed/ieee_cis_fraud/federated_data/bank_a/
data/processed/ieee_cis_fraud/federated_data/bank_b/
data/processed/paysim/federated_data/bank_a/
data/processed/paysim/federated_data/bank_b/
```

Each dataset writes `bank_split_summary.json`. Confirm `constraints.exclusive_assignment` is true before training.

## 4. Train one biometric model locally

Use these commands to validate a model and its data path before federated training. Replace the events path or target user when required by the local data layout.

```powershell
train-biometric-bilstm-cnn --target-user-id <USER_ID> --events-path data/processed/mouse_dynamics/mouse_events.csv --heldout-validation-fraction 0.2 --epochs 10
```

```powershell
train-biometric-siamese-tcn --target-user-id <USER_ID> --events-path data/processed/mouse_dynamics/mouse_events.csv --heldout-validation-fraction 0.2 --epochs 10
```

Use `--all-users` instead of `--target-user-id` for a batch of local user models:

```powershell
train-biometric-bilstm-cnn --all-users --events-path data/processed/mouse_dynamics/mouse_events.csv --heldout-validation-fraction 0.2 --epochs 20
```

Both standalone trainers accept `--heldout-validation-fraction 0.2`. It keeps
source-training sessions for training, splits target-user source-test sessions
by session, and assigns non-target impostor identities to either validation or
final test. Impostor identities can overlap training, so this is not
unseen-impostor evaluation. The fraction applies to target sessions and
impostor identities; the overall validation session proportion can differ.
Without the option, the strict unseen-impostor split remains the default and
fails on the current dataset because no unseen impostor identities exist.
These standalone commands evaluate test data at the end of each run unless
Siamese-TCN uses `--skip-test-evaluation`. The federated tuning workflow below
also supports validation-only model selection.
Standalone outputs default to `artifacts/mouse_authentication/`.

Siamese-TCN selects its best epoch by validation EER using a reference built
from genuine training sessions, and refreshes balanced training pairs each
epoch. F1 calibration is the default. To compare seeds without scoring the
final test set, fix the split seed and write each run to a separate path:

```powershell
train-biometric-siamese-tcn --target-user-id user35 --events-path data\processed\mouse_dynamics\mouse_events.csv --heldout-validation-fraction 0.2 --epochs 20 --random-seed 7 --split-seed 42 --skip-test-evaluation --max-validation-far 0.01 --output-path outputs\siamese_validation_seed7\user35.pt
```

`--max-validation-far 0.01` is optional, not the default: it maximizes
validation recall subject to at most 1% validation FAR; ties can result in a
reject-all threshold above 1. This is not a guarantee of test FAR and may
increase false rejects. Siamese standalone inference returns full-precision
score and threshold. The checkpoint and metrics JSON record training
diagnostics and calibration settings; `biometric_analysis.validation_operating_point`
contains validation FAR and FRR. A validation-only run saves `final_test` and
`final` as null and does not produce test curves. Keep the final test untouched
during selection, then run the chosen configuration once without
`--skip-test-evaluation` (this retrains) on a fresh reserved test set. Do not
retune on that result; the previously inspected test results are not fresh. More genuine
sessions and repeated seeds are needed to judge whether performance improves.
The federated trainer also supports this optional FAR constraint. Siamese training honors `--contrastive-margin`; `--random-seed` seeds
model and pair randomness, while `--split-seed` fixes the split independently
(default: the random seed).

For federated Siamese-TCN inference, the reference embedding and local anomaly
baseline use resolved genuine training sessions only. New federated runs also
save the bank-local scaler fitted on all local training sessions, including
impostors, so calibration and verification use the same scaling, clipping and
padding. Test sessions never build the local profile.

## 5. Run the canonical two-bank biometric FL experiment

The default experiment is a three-round cross-silo simulation with exactly two clients: `bank_a` and `bank_b`.
The examples in this section evaluate test data each round unless
`--skip-test-evaluation` is added. For the novelty workflow, use section 2.4
instead and keep test evaluation disabled during model selection.

```powershell
train-biometric-federated-fl --model-type siamese_tcn --rounds 3 --local-epochs 2 --heldout-validation-fraction 0.2 --random-seed 42 --output-root outputs/federated_learning --secure-mode clip_noise --secure-max-norm 10.0 --secure-sigma 0.001 --personalization-mode blend --personalization-alpha 0.7 --debug
```

By default, the run uses random initialization created by the FL server. Bank A
and Bank B receive the same initial model state. Use a separate output root for
the primary random-initialized baseline:

```powershell
train-biometric-federated-fl --model-type siamese_tcn --rounds 3 --local-epochs 2 --heldout-validation-fraction 0.2 --random-seed 42 --output-root outputs/biometric_fl_siamese_tcn_random --debug
```

For an optional pretrained comparison, provide a compatible checkpoint
explicitly and use a different output root:

```powershell
train-biometric-federated-fl --model-type siamese_tcn --pretrained-checkpoint path\to\approved_public_checkpoint.pt --rounds 3 --local-epochs 2 --heldout-validation-fraction 0.2 --output-root outputs/biometric_fl_siamese_tcn_pretrained --debug
```

The run manifest records `initialization_type` as `random` or `pretrained`.
Pretrained initialization never silently discovers an older checkpoint. Do not
initialize from a model trained only on Bank A or Bank B. Exactly two clients
participate: `bank_a` and `bank_b`.

Run the BiLSTM-CNN variant with the same bank isolation and round lifecycle:

```powershell
train-biometric-federated-fl --model-type bilstm_cnn --rounds 3 --local-epochs 2 --heldout-validation-fraction 0.2 --random-seed 42 --output-root outputs/federated_learning_bilstm_cnn --personalization-mode blend --personalization-alpha 0.7 --debug
```

The PowerShell wrapper provides the same canonical run:

```powershell
.\scripts\run_biometric_fl.ps1 -ModelType bilstm_cnn -Rounds 3 -LocalEpochs 2 -Debug
```

Each round follows this order:

1. The server broadcasts the current global model.
2. Bank A and Bank B train only on their own data.
3. Optional update defense checks and secure-aggregation transforms run.
4. FedAvg combines accepted updates using sample counts.
5. Each bank is evaluated with a threshold calibrated for that round; test evaluation is skipped if `--skip-test-evaluation` is set.
6. Optional personalized bank models are saved separately from the global model.

Expected output shape:

```text
outputs/federated_learning/
  federated_run_summary.json
  round_1/
    bank_a/{model.pt,metrics.json,thresholds.json,diagnostics.json}
    bank_b/{model.pt,metrics.json,thresholds.json,diagnostics.json}
    global/{model.pt,metrics.json}
  round_2/
  round_3/
```

Use `--disable-secure-aggregation` to run a plain FedAvg baseline. Security experiments are opt-in:

```powershell
train-biometric-federated-fl --enable-security-defense --enable-poisoning --poisoning-bank bank_b --poisoning-rate 0.1 --heldout-validation-fraction 0.2 --debug
```

The secure aggregation implementation is a reproducible simulation using clipping and/or Gaussian noise; it is not production cryptography.

### Validation-only FRR comparison

F1 remains the default threshold objective and `clip_noise` remains the
existing default aggregation mode. To compare clipping trainable parameter
updates instead of whole model states, without inspecting test metrics:

```powershell
.\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.fl_trainer --model-type siamese_tcn --rounds 3 --local-epochs 3 --random-seed 7 --split-seed 42 --heldout-validation-fraction 0.2 --secure-mode update_clip_noise --max-validation-far 0.05 --personalization-mode none --skip-test-evaluation --output-root outputs\biometric_fl_frr_update_seed7
```

For a matched baseline use `--secure-mode clip_noise` and a distinct output
root, keeping every other argument fixed. Repeat with other `--random-seed`
values while keeping `--split-seed` fixed; repeat for different targets using
`--bank-a-target-user-id` and `--bank-b-target-user-id`. The example 5% cap
is illustrative, not a recommended deployment target. Omitting
`--max-validation-far` retains F1 selection; the optional cap maximizes
validation recall subject to the cap, may reject all, and does not guarantee
test FAR. Read per-bank validation FAR, FRR, recall and EER in each
`federated_run_summary.json`; no test metrics are written when
`--skip-test-evaluation` is set. Do not run the policy test evaluator during
selection. `update_clip_noise` clips and noises trainable parameter deltas;
BatchNorm buffers are averaged separately. Both modes are simulations, not
cryptographic aggregation or a differential-privacy guarantee.

Each new `round_<n>\bank_a\thresholds.json` (and Bank B equivalent) contains the bank-training
scalers used during threshold calibration. The Test Center applies these same
scalers to queries and genuine enrollment, including valid-length masking and
clipping. In strict split mode, the enrollment reference excludes genuine
training sessions reserved for validation, using the recorded split seed.
Thresholds are calibrated for the central model and one bank target, not for
every local model or user; the UI warns when a local model is selected.
The policy evaluator rejects new runs if reconstructed training scalers no
longer match the saved calibration scalers.
Legacy artifacts without scalers retain their prior scoring behavior but
show a warning because their runtime preprocessing does not match calibration;
retrain and recalibrate in a new output root. Their historical demo scores and
test results must not be presented as evidence of the corrected scoring path.

## 5.1 Re-run the biometric policy experiment

Use `--heldout-validation-fraction 0.2` to allocate target-user source-test
sessions and non-target impostor identities between validation/calibration and
final evaluation. The overall session proportions can differ from 20% / 80%
because identities are assigned as whole groups. Target-user sessions are
split by session; non-target impostor identities are assigned wholly to either
validation or final test. The current source data has all four non-target
source-test identities represented in training, so this protocol does not
support a claim of unseen-impostor generalization. It does keep validation and
final-test impostor identities disjoint.
With four source-test impostor identities per bank, the deterministic split
uses one for validation and three for final test. The final-test set is small
at the identity level; the reported paired-session bootstrap intervals do not
capture between-identity uncertainty.

The previous `outputs/biometric_policy_evaluation/policy_comparison.json` is
marked `superseded`: the legacy split selector duplicated target-user illegal
test sessions in the impostor cohort. Do not cite its metrics. First compare a
small predeclared learning-rate/weight-decay grid. Each run uses the same
random seed, three-round cap, 20-epoch local cap, validation-EER patience of 3,
held-out split, and bank-local 10% validation review target. Test evaluation is
disabled during model selection:

```powershell
.\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.fl_trainer --model-type siamese_tcn --rounds 3 --local-epochs 20 --early-stopping-patience 3 --early-stopping-min-delta 0.001 --learning-rate 0.0003 --weight-decay 0.0001 --heldout-validation-fraction 0.2 --quality-review-rate 0.1 --random-seed 42 --output-root outputs/biometric_policy_tuning/lr_3e-4_wd_1e-4 --disable-secure-aggregation --personalization-mode none --skip-test-evaluation; .\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.fl_trainer --model-type siamese_tcn --rounds 3 --local-epochs 20 --early-stopping-patience 3 --early-stopping-min-delta 0.001 --learning-rate 0.001 --weight-decay 0.0001 --heldout-validation-fraction 0.2 --quality-review-rate 0.1 --random-seed 42 --output-root outputs/biometric_policy_tuning/lr_1e-3_wd_1e-4 --disable-secure-aggregation --personalization-mode none --skip-test-evaluation; .\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.fl_trainer --model-type siamese_tcn --rounds 3 --local-epochs 20 --early-stopping-patience 3 --early-stopping-min-delta 0.001 --learning-rate 0.001 --weight-decay 0.001 --heldout-validation-fraction 0.2 --quality-review-rate 0.1 --random-seed 42 --output-root outputs/biometric_policy_tuning/lr_1e-3_wd_1e-3 --disable-secure-aggregation --personalization-mode none --skip-test-evaluation
```

Select the shared learning rate and weight decay with the lowest mean Bank A /
Bank B validation EER at the last common completed round, reading
`rounds[].banks.<bank>.validation.eer` in each
`federated_run_summary.json`. Do not select from test metrics. Each bank's
local trainer stops after 3 validation-EER epochs without at least `0.001`
improvement and restores its best epoch; `training_diagnostics` records the
epochs run, best epoch, and stop reason.

Train a fresh final source model with the selected values. Keep test evaluation
disabled until the policy evaluator runs once on the final model:

```powershell
$SelectedLearningRate = 0.001; $SelectedWeightDecay = 0.0001; .\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.fl_trainer --model-type siamese_tcn --rounds 3 --local-epochs 20 --early-stopping-patience 3 --early-stopping-min-delta 0.001 --learning-rate $SelectedLearningRate --weight-decay $SelectedWeightDecay --heldout-validation-fraction 0.2 --quality-review-rate 0.1 --random-seed 42 --output-root outputs/biometric_policy_source_corrected --disable-secure-aggregation --personalization-mode none --skip-test-evaluation; .\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.policy_experiment --run-root outputs/biometric_policy_source_corrected --output-root outputs/biometric_policy_evaluation_corrected
```

The validation-derived bank-local event-count cutoff targets approximately
10% review on validation; the observed final-test rate may differ. The
evaluator compares similarity-only, similarity plus a local anomaly veto, the
full quality/similarity/anomaly policy, and a high-similarity anomaly-override
ablation on identical final-test sessions. It reports per-bank and combined
precision, recall, F1, FAR/FRR, raw-similarity EER/ROC-AUC, review/coverage,
and paired intervals. A pre-run raw-count audit (not an authentication result)
predicts nonzero final-test review in both banks: 8.4% for Bank A and 11.6% for
Bank B after validation calibration. The evaluator must confirm these on the
fresh run. Its output also states that impostor identity separation is
validation-vs-final-test only. No independent `is_outlier` labels exist, so
outlier precision/recall remain unavailable.

The corrected result is written to
`outputs/biometric_policy_evaluation_corrected/policy_comparison.json`.
Profiles and bank-specific thresholds remain bank-local and are excluded from
the comparison JSON and global checkpoints. These are direct-export tests in
an in-process simulation, not cryptographic privacy or protection against
model-update inference.

## 5.2 Test the biometric models in Streamlit

Start the dashboard:

```powershell
python -m streamlit run src/app/ui/streamlit_app.py --server.port 8501
```

Open **Biometric Test Center**, choose the model architecture, central or
bank-local scope, bank partition, enrolled user, and an existing session. Then
select available random and pretrained run artifacts. The page scores the same
session against every available run and labels a missing comparison as
unavailable. Each result includes the decision, raw score, validation-calibrated
confidence, threshold, confidence margin, initialization type, model round, and
artifact path. Legacy artifacts without calibration use identity confidence and
are labeled accordingly. The Test Center and policy evaluator select the last
completed round in `federated_run_summary.json`, not a higher-numbered directory
left by an older run. Legacy runs without a summary fall back to the highest
round directory with a warning. A missing recorded round or bank threshold is
an error. Restart Streamlit after updating the code; scoring is refreshed on
each verification. Raw score, threshold, and margin show nine decimal places so
close values remain distinguishable; this precision does not establish model
quality. It is a visual demonstration workflow only; it does not provide real banking
authentication or account access.

The separate **Final recommendation** is a demonstration, not the existing
raw-score biometric policy: confidence below the block cutoff gives `block`,
confidence below the allow cutoff gives `trigger_mfa`, and confidence at or
above it gives `allow`. Low session quality overrides these bands to
`manual_review`; the **Simulate insufficient session quality** checkbox can
demonstrate this without changing the actual quality result. The **Simulate a
failed MFA challenge** checkbox overrides everything to `block`. Nothing is
enforced and no actual MFA is performed.
Adjustable standard cutoffs are 0.5 and 0.9. For the central
`biometric_fl_siamese_tcn_random` run, a selected-by-default historical round-3
demo preset uses 0.04/0.042561 for Bank A and 0.06/0.0693253 for Bank B.
These bank-specific bands were tailored to inspected examples, not validation
data, and may not work after retraining. The same chosen bands apply to both
comparison runs. They must not be used as security thresholds.

Select **Calculate SHAP feature explanations (slower)** before verification to
compute approximate local Kernel SHAP contributions to confidence for complete
input channels, relative to genuine enrollment-training channel means. The
baseline plus signed contributions reconstructs the explained confidence.
Masked combinations can be unrealistic; these values are not causal and do not
explain quality or simulated-MFA overrides. Legacy identity confidence and
preprocessing warnings remain applicable.

For the Phase 2 comparison, select **Novelty comparison** in the existing
Test Center. Choose the architecture, source run directory, matched per-seed
JSON and bank-private artifact root, then the bank and session owner/session.
The enrolled target comes from the source run and may differ from the session
owner. Select **Run / refresh novelty comparison**; switch global, bank blend
and bank fine-tune or the authentication-only, independent-anomaly and
anomaly-plus-quality policies without changing the selected session. The cards
show the raw score, calibrated confidence, independent reconstruction error and
demo-only recommendation with a rule trace. Each condition uses its own
validation-calibrated threshold; anomaly error is not a probability. Missing or
incompatible artifacts are reported rather than substituted.
The source checkpoint is checked against the matched JSON. Legacy private
artifacts lack complete provenance, so their linkage is unverified and the
validation quality cutoff is reconstructed locally. New private artifacts
record provenance and the cutoff. Neither proves that the dataset is unchanged.

The prefilled paths use `outputs\biometric_novelty_phase1_smoke_siamese_seed42`,
`outputs\biometric_novelty_phase1_smoke_results_v2\siamese_tcn_seed42.json`,
and `outputs\biometric_novelty_phase1_smoke_private_v2\siamese_tcn_seed42` for
Siamese-TCN. BiLSTM-CNN uses
`outputs\biometric_novelty_phase1_smoke_bilstm_cnn_seed42`,
`outputs\biometric_novelty_phase1_smoke_results_v2\bilstm_cnn_seed42.json` and
`outputs\biometric_novelty_phase1_smoke_private_v2\bilstm_cnn_seed42`.
These are one-round, one-epoch validation-only smoke tests, not final
evidence. The test data has already been inspected and impostor identities occur
in training. This in-process simulation does not enforce MFA or access decisions.

For Phase 3 evidence charts, launch the dedicated dashboard:

```powershell
.\.venv\Scripts\python.exe -m streamlit run src\app\ui\streamlit_biometric_app.py --server.port 8502 --server.address 127.0.0.1
```

Open **Federated Learning Outputs** > **Experimental evidence**. Supply the
expected model seeds and one source run directory and matched public result JSON
per seed in the same order. The defaults use seeds 42, 43 and 44 from
`outputs\biometric_novelty_phase1_smoke_results_v2`; the first Siamese run is
`outputs\biometric_novelty_phase1_smoke_siamese_seed42`, while the remaining
Siamese runs and BiLSTM-CNN runs use
`outputs\biometric_novelty_phase1_smoke_<architecture>_seed<seed>`.
The view recomputes aggregates from the source/result pairs and checks seed,
run configuration and global-checkpoint hashes; missing or incompatible sets
are reported as unavailable.

Choose a bank and architecture to see policy FAR, FRR, MFA, manual review and
non-review coverage, personalisation results, per-seed metrics and paired-delta
plots. Policy FAR/FRR compare immediate allow against non-allow, so MFA and
review are both non-allow. Seed-percentile whiskers are descriptive spread,
not confidence intervals. Paired-session bootstrap intervals hold fitted models
and thresholds fixed, exclude and report single-class replicates, and do not
capture between-identity uncertainty. Compatible architecture configurations
are displayed descriptively: without dataset hashes, identical sessions cannot
be verified. Checkpoint size includes serialized metadata; training time is
unavailable. The prefilled results are validation-only smoke tests, not final
evidence; MFA and review remain unenforced recommendations.

For Phase 4, open **Biometric Test Center** > **Novelty comparison** and enable
**Presentation mode**. The diagram shows in-process Bank A/B aggregation; the
limitations panel explains that unseen-impostor detection is not established and
MFA/review are not enforced. The curated selector offers deterministic
enrolled-owner and different-owner training examples when available; these are
demonstrations, not generalisation evidence or guaranteed outcomes. Select
**Use demonstration example**, then **Run / refresh novelty comparison**.
The existing bank, owner, session, model and policy controls remain available.

The evidence strip reports comparison-file presence (not compatibility),
selected-model calibration only after successful scoring, and completed seed
count, evaluation split, split seed and identity protocol for an explicitly
supplied complete matched set.
Configure its seeds and ordered source/result paths under **Presentation evidence
sources**; the selected comparison pair must belong to that set. Defaults use
the Phase 3 seeds 42, 43 and 44 validation-only smoke artifacts. Missing or
incompatible evidence is unavailable; dataset identity and exact sessions are
not verified. Legacy calibration provenance warnings remain applicable.

For Phase 5, run the focused dashboard and matched-evaluation checks:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'; .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests\unit\test_matched_comparison_page.py tests\unit\test_matched_evidence_page.py tests\unit\test_matched_evidence_data.py tests\unit\test_matched_inference.py tests\unit\test_matched_evaluation.py tests\unit\test_matched_summary.py
```

In the dashboard, exercise both architectures and banks: select a demonstration
example, refresh scoring, and switch model and policy while checking that the
session remains selected. Inspect unavailable states by entering a missing
artifact path; restore the original path afterward. The tests verify
model-specific calibration, missing and mixed private artifacts, and chart
values against synthetic matched source results. The prefilled real runs remain
validation-only smoke tests, not final-test evidence.

## 6. Run biometric FL through HTTP

The optional HTTP mode exposes the same two-bank trainer behind FastAPI. The server owns the orchestration and still enforces Bank A/Bank B isolation inside the trainer; it is an API process boundary, not production distributed networking.

Start the API:

```powershell
.\scripts\run_api.ps1
```

Check it:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Start a three-round run through the API:

```powershell
$body = @{ rounds = 3; local_epochs = 2; model_type = "bilstm_cnn"; random_seed = 42; output_root = "outputs/federated_learning_api"; personalization_mode = "blend"; personalization_alpha = 0.7 } | ConvertTo-Json; Invoke-RestMethod -Uri http://127.0.0.1:8000/fl/biometric/run -Method Post -ContentType "application/json" -Body $body
```

The run is synchronous and returns the same summary written to `federated_run_summary.json`.

## 7. Run tabular fraud FL

The tabular workflow uses Flower's in-process simulation. It supports vertical feature partitioning and horizontal row partitioning.

IEEE-CIS:

```powershell
fl-tabular-sim --dataset ieee_cis --partition-mode horizontal --rounds 3 --num-clients 2 --output-dir artifacts/federated_learning
```

PaySim:

```powershell
fl-tabular-sim --dataset paysim --partition-mode horizontal --rounds 3 --num-clients 2 --output-dir artifacts/federated_learning_paysim
```

The simulation writes federated metrics, global model artifacts, partition metadata, and SHAP summaries under the selected output directory.

## 8. Run temporal graph fraud training

The temporal GNN path is a separate centralized graph workflow. It uses the processed graph features and writes model and metric artifacts under the configured output location.

```powershell
train-graph-fraud --help
```

Use the dataset and configuration arguments shown by the installed CLI for the selected graph experiment.

## 9. Explainability and monitoring

Biometric round metrics, thresholds, diagnostics, and the run manifest are stored with the federated outputs. Tabular FL stores SHAP artifacts alongside its federated results.

To inspect the available FL runs in the monitoring UI:

```powershell
python -m streamlit run src/app/ui/streamlit_app.py --server.port 8501 --server.address 127.0.0.1
```

Open the **FL Security Monitoring** page and select a run under `outputs/`. The page can display weighted global metrics, per-bank ROC-AUC/EER trajectories, thresholds, diagnostics, and security events when those artifacts exist.

## 10. Verification

Run the test suite:

```powershell
python -m pytest
```

For a fast syntax check:

```powershell
python -m compileall -q src
```

Validate the policy evaluation entry point:

```powershell
.\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.policy_experiment --help
```

Create the novelty-experiment manifest for independent anomaly, bank personalisation, and uncertainty-aware repeated-seed runs:

```powershell
summarize-biometric-novelty --architecture siamese_tcn --model-seeds 42,43,44 --split-seeds 42 --personalisation global,blend,finetune --output outputs/biometric_novelty_comparison/manifest.json
```

The manifest is a plan, not a completed experiment. Use validation-only FL runs
with `--skip-test-evaluation` during model selection. Independent anomaly models
and their scalers and thresholds remain bank-local. Paired-session bootstrap
intervals exclude and report single-class replicates; seed percentiles describe
observed spread, not confidence intervals. The previously inspected test slice
is not a fresh independent test and does not establish unseen-impostor performance.

For a completed validation-only run with explicit target users, evaluate global,
blend and fine-tuned models and independent anomaly policies on matched validation
sessions (replace paths and target users for your run):

```powershell
.\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.matched_evaluation --run-root outputs\biometric_novelty_phase1_smoke_siamese_seed42 --bank-a-target-user-id user15 --bank-b-target-user-id user12 --anomaly-root outputs\novelty_example_private --output outputs\novelty_example\validation.json; .\.venv\Scripts\python.exe -m app.agents.federated_learning.biometric.matched_summary --help
```

The private root contains each bank's independently calibrated models, scalers
and anomaly model; the public JSON contains aggregate metrics only. The evaluator
defaults to validation; `--final-test` requires a run without per-round test
evaluation and should be used only after all choices are frozen. The summary
requires three distinct matched seeds and verifies each global checkpoint hash.
Validation thresholds and validation metrics use the same split, so validation
results are for development, not unbiased final-test performance. One-round,
one-epoch smoke summaries for both architectures and three seeds are in
`outputs\biometric_novelty_phase1_smoke_results_v2`; they are not final results.

For a minimal FL smoke run:

```powershell
train-biometric-federated-fl --rounds 1 --local-epochs 1 --heldout-validation-fraction 0.2 --model-type siamese_tcn --output-root outputs/federated_learning_smoke --personalization-mode none
```

Check the following before considering a run valid:

- Both banks have data and produce per-round artifacts.
- Bank A and Bank B have no overlapping users/entities according to the relevant split summary.
- Every round contains global and bank-local metrics.
- Bank thresholds used for test evaluation are persisted under that bank; global round artifacts do not contain bank thresholds.
- The policy comparison JSON contains aggregate/per-bank metrics and no raw sessions, user/session IDs, or profile payloads.
- The global model is distinct from optional personalized bank models.
- Repeating a run with the same seed reproduces the deterministic split and non-noisy metrics.

## 11. Output map

```text
data/raw/                         Source datasets
data/processed/                  ETL and bank-split data
artifacts/                       Trained model and explainability artifacts
outputs/federated_learning/      Two-bank biometric FL rounds
outputs/biometric_policy_tuning/       Validation-only hyperparameter runs
outputs/biometric_policy_source_corrected/ Fresh source model for policy evaluation
outputs/biometric_policy_evaluation_corrected/ Corrected policy metrics JSON
artifacts/federated_learning/    Tabular Flower FL artifacts
outputs/eda/<bank_name>/          Mouse EDA figures, tables, reports
mlruns/                           MLflow tracking data
```

## 12. M.Tech dissertation pipeline (thesis/)

The dissertation experiments are independent of the mouse-dynamics pipeline and use the public CMU keystroke data (CPU only). Run from `thesis\`:

```powershell
python code\get_data.py            # downloads data\cmu.csv (git-ignored)
python code\run_main.py            # centralised / local / FedAvg / FedProx / DP, 5 seeds
python code\run_secagg.py          # secure-aggregation simulation
python code\run_mfa.py             # risk-based MFA simulation
python code\run_ablation.py        # mu, local epochs, number of clients (3 seeds)
python code\report.py              # results\summary.json and figures\
python code\run_peruser.py         # per-user EER analysis
python code\build_docx.py ..\dissertation\Dissertation.docx   # pass 1
# convert to PDF (LibreOffice), then:
python code\measure_pdf.py ..\dissertation\Dissertation.pdf     # writes build\pages.json
python code\build_docx.py ..\dissertation\Dissertation.docx build\pages.json   # pass 2 (page numbers in Index/lists)
python code\validate_docx.py       # margins, fonts, spacing, body pages >= 60, references >= 25, citation order
```

Outputs: `thesis/results/*.json`, `thesis/figures/*.png`, `dissertation/Dissertation.docx` and `.pdf`. Chapters are plain text in `thesis/text/`; references live in `thesis/code/refs.py`. Only measured results may appear in the text.


Run the smallest relevant workflow first, verify its outputs, and then move to federated training. Do not merge bank directories or evaluate a bank model against the other bank’s raw data.
## 13. Two-bank live keystroke demo (demo/)

From the repository root:

```powershell
pip install -r demo\requirements.txt
python thesis\code\get_data.py
python -m uvicorn demo.server:app --port 8000   # open http://127.0.0.1:8000
python demo\test_demo.py                         # end-to-end check
python demo\check_capture.py                     # browser capture formula check
```

See `demo/README.md` and `demo/VIVA_SCRIPT.md`.
