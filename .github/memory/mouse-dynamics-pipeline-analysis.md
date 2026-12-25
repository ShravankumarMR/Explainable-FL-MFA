# Mouse Dynamics Pipeline Analysis

## 2026-11 Update (Siamese validation-only experiments)
- Standalone Siamese runs support `--skip-test-evaluation`, `--split-seed`, and optional `--max-validation-far`; default calibration still maximizes F1. Output checkpoints and metrics include training diagnostics, and validation-only metrics have null `final_test` and `final`.
- Epoch validation uses only the genuine training-session reference. Pairs refresh deterministically under the run seed, with no genuine self-pairs; Siamese inference retains score/threshold precision. The held-out split still does not establish unseen-impostor generalization.

## 1. EXACT FILE PATHS (All Exist)

### ETL Pipeline
- **Main Pipeline**: [src/app/data_engineering/pipelines/mouse_dynamics_pipeline.py](src/app/data_engineering/pipelines/mouse_dynamics_pipeline.py)
- ETL preserves nullable `is_illegal` and emits `is_illegal_known`, `label_source`, and `label_status` in event and session-summary outputs.
- `label_status=unknown` remains available for EDA and is never imputed to legal.

### Mouse Authentication Agent (Biometric Model)
- **Config**: [src/app/agents/biometric/mouse_authentication/config.py](src/app/agents/biometric/mouse_authentication/config.py)
- **Data Module**: [src/app/agents/biometric/mouse_authentication/data.py](src/app/agents/biometric/mouse_authentication/data.py)
- **Training Dispatcher**: [src/app/agents/biometric/mouse_authentication/train.py](src/app/agents/biometric/mouse_authentication/train.py)
- **BiLSTM-CNN Train**: [src/app/agents/biometric/mouse_authentication/bilstm_cnn_train.py](src/app/agents/biometric/mouse_authentication/bilstm_cnn_train.py)
- **Siamese TCN Train**: [src/app/agents/biometric/mouse_authentication/siamese_tcn_train.py](src/app/agents/biometric/mouse_authentication/siamese_tcn_train.py)

### EDA & Notebooks
- **EDA Notebook**: [notebooks/mouse_dynamics_eda.ipynb](notebooks/mouse_dynamics_eda.ipynb)

---

## 2. KEY FUNCTIONS/CLASSES/CLI ARGS

### ETL Pipeline Functions
- `stage_mouse_dynamics_raw_data(source_root, target_root)` - Copies challenge dataset
- `run_mouse_dynamics_etl(raw_path, output_path)` - Main ETL: loads sessions, creates events + session_summary
  - Processes both "training" and "test" splits
  - Loads labels from public_labels.csv
  - Adds columns: split, user_id, session_id, is_illegal, is_illegal_known, label_source, label_status
- Helper functions:
  - `_load_session_frame(session_file)` - Reads CSV, renames columns, computes dx/dy/dt/distance/speed/event_flags
  - `_iter_session_files(base_dir, split)` - Iterates training_files/ and test_files/ dirs
  - `_load_public_labels(labels_path)` - Maps session filenames to is_illegal labels
  - `_write_frame(frame, path)` - Writes CSV or Parquet

### Data Module Classes/Functions
- `MouseSequenceFeatureConfig` (dataclass) - Timing/movement features, max/min sequence length
- `MouseAuthenticationModelConfig` (dataclass) - LSTM/CNN/projection params
- `MouseAuthenticationTrainingConfig` (dataclass) - batch_size, epochs, validation_fraction, random_seed, etc.
- `create_mouse_authentication_dataloaders()` - Main API for creating train/val/test loaders for a target_user_id
- `_build_subject_disjoint_indices()` - **Split logic**: Uses training/test split + stratifies genuine/impostor users
- `_build_session_samples()` - Loads sessions, labels them, resamples/pads sequences
- `FeatureScaler` - Per-feature min-max normalization from training set

### BiLSTM-CNN Training CLI Args
```
--target-user-id          # Legitimate user identifier (required unless --all-users)
--all-users               # Train one model per available user
--events-path             # Path to events CSV (required)
--output-path             # Model output .pt file (default: artifacts/mouse_authentication/bilstm_cnn/{user_id}.pt)
--max-sequence-length     # Default 256
--min-sequence-length     # Default 8
--lstm-hidden-size        # Default 64
--lstm-layers             # Default 2
--cnn-channels            # Default [32, 64]
--projection-dim          # Default 64
--dropout                 # Default 0.2
--batch-size              # Default 32
--learning-rate           # Default 1e-3
--weight-decay            # Default 1e-4
--epochs                  # Default 10
--validation-fraction     # Default 0.2
--random-seed             # Default 42
--decision-threshold      # Default 0.5
--device                  # Default auto-detect (cuda/cpu)
--disable-mlflow          # Disable MLflow tracking
--mlflow-tracking-uri     # Override MLflow URI
--mlflow-experiment-name  # Default "mouse_authentication"
--mlflow-run-name         # Default auto-generated
```

---

## 3. CURRENT INPUT/OUTPUT PATH HANDLING

### ETL Pipeline (mouse_dynamics_pipeline.py)
```
Raw Input:    data/raw/mouse_dynamics_challenge/
  ├── training_files/{user_id}/session_*
  ├── test_files/{user_id}/session_*
  └── public_labels.csv

Output:       data/processed/mouse_dynamics/
  ├── mouse_events.csv                          # All events with split/user_id/session_id/is_illegal
  └── mouse_events_session_summary.csv          # Aggregated stats per session
```

### EDA Notebook (mouse_dynamics_eda.ipynb)
```
Input:
  DATA_PROCESSED = project_root / 'data' / 'processed' / 'mouse_dynamics'
  - events_file = DATA_PROCESSED / 'mouse_events.csv'
  - summary_file = DATA_PROCESSED / 'mouse_events_session_summary.csv'

Output:
  OUTPUT_DIR = project_root / 'notebooks' / 'eda_outputs'
  - figures/ (PNG visualizations)
  - tables/ (CSV summaries)
  - EDA_SUMMARY_REPORT.txt
```

### Training (bilstm_cnn_train.py / siamese_tcn_train.py)
```
Input:
  --events-path (e.g., data/processed/mouse_dynamics/mouse_events.csv)

Output:
  --output-path (default: artifacts/mouse_authentication/{model_type}/{user_id}.pt)
  OR with --all-users: artifacts/mouse_authentication/{model_type}/{user_id}.pt for each user
```

---

## 4. WHERE TO ADD BANK-AWARE PARAMETERIZATION WITH MINIMAL DUPLICATION

### Minimal Duplication Strategy

1. **Modify ETL Output (lowest cost)**
   - Add `bank_id` column when loading sessions in `run_mouse_dynamics_etl()`
   - Extract from session file path or from optional labels file with bank metadata
   - No code duplication: single ETL pass adds bank_id to both output files

2. **Add Bank Filter to Data Module**
   - Extend `MouseSequenceFeatureConfig` or create `BankFilterConfig` (bank_id whitelist)
   - Modify `_build_session_samples()` to filter by bank_id before building samples
   - One change in data loading logic, used everywhere

3. **Add Bank Param to Training CLI**
   - Add `--bank-id` or `--bank-ids` argument to bilstm_cnn_train.py
   - Pass to `create_mouse_authentication_dataloaders()` via new optional param
   - Let data module handle filtering internally

### Where NOT to Add It
- Don't duplicate session filtering logic in both EDA + training
- Don't create separate pipeline files per bank
- Don't hardcode paths per bank

### Implementation Order
1. ETL: Add bank_id extraction (1 function change)
2. Data Module: Add optional bank filter param (1 function change)
3. Training CLI: Add --bank-ids argument (3-4 lines)
4. EDA: Add optional bank filter section (for visualization)

---

## 5. CURRENT SPLIT LOGIC & DATASET LIMITATIONS

### Legacy subject-disjoint mode

`_build_subject_disjoint_indices()` partitions source-training impostor
identities between model training and validation, then selects non-target
source-test identities unseen during source training. Target-user source-test
sessions are evaluated separately. The non-target impostor candidate set must
exclude the target user so target-user illegal sessions cannot be duplicated as
“unseen impostors.”

The current data cannot satisfy the legacy unseen-impostor requirement: each
bank has four non-target identities in source test, and all four also occur in
source training. Legacy mode therefore raises instead of fabricating an
unseen-impostor cohort.

### Corrected held-out validation mode

For the thesis policy experiment, set `heldout_validation_fraction=0.2`:

- Keep all source-training sessions for model training.
- Split target-user source-test sessions by session into calibration and final test.
- Assign each non-target source-test identity wholly to either calibration or final test.
- Keep impostor identities disjoint between calibration and final test.
- Do not claim final-test impostor identities are unseen during training.

This protocol preserves the training identities and measures held-out-session
behavior for impostor identities seen during training. During hyperparameter
selection pass `--skip-test-evaluation`; evaluate the untouched final-test slice
once after model settings are fixed.

Standalone `train-biometric-bilstm-cnn` and `train-biometric-siamese-tcn` expose
the same mode via `--heldout-validation-fraction 0.2`. Without the option they
retain the strict unseen-impostor default. The global source data audit found
legacy mode fails and held-out mode constructs a valid split for all 10
training targets. The requested fraction applies to target sessions and
impostor identities, not an exact fraction of overall sessions. Standalone
training evaluates test metrics and is not the validation-only HPO workflow.

The previous 339-session policy comparison duplicated target-user illegal
source-test sessions in the impostor cohort and is superseded. Do not cite its
metrics.

### Leak Risks with Bank-Aware Scenario

**Potential leaks if NOT careful**:
1. **Cross-bank leakage**: If genuine sessions from target_user exist in multiple banks, validation/test might see patterns from training
   - Fix: Filter by bank_id BEFORE splitting (not after)
2. **Impostor user contamination**: Same impostor user from different banks treated as different
   - Risk: Val impostor user ID "user_123" from bank_A might have sessions in bank_B's test
   - Fix: Enforce bank_id prefix in user_id OR add bank_id to stratification logic

### Recommended Bank-Aware Split Change
```python
# In _build_subject_disjoint_indices, after loading samples:
if bank_filter is not None:
    mask = user_ids.apply(lambda u: extract_bank(u) == bank_filter)
    # Filter all indices BEFORE stratification
    user_ids = user_ids[mask]
    # ... proceed with existing logic
```

---

## Summary: Bank-Aware Path Forward

- **ETL**: Add bank_id column (extract from metadata)
- **Data**: Add optional bank filter in `_build_session_samples()` and in dataloaders
- **Training**: Add --bank-ids CLI arg
- **Split safety**: Filter by bank BEFORE stratification to prevent cross-bank leakage
- **Minimal duplication**: One filter applied consistently across all modules
