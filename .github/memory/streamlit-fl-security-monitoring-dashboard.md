# Streamlit FL Security Monitoring Dashboard Notes (2026-05-24)

## Scope Added
- Added a dedicated dashboard page named FL Security Monitoring in the Streamlit sidebar.
- Implemented an end-to-end federated progression and security visualization flow for research/demo use.

## Files Updated
- src/app/ui/streamlit_app.py

## Data Sources Used
- Any outputs/**/federated_run_summary.json discovered under outputs/
- Optional round artifacts when present:
  - outputs/<run>/round_<n>/<bank>/threshold.json
  - outputs/<run>/round_<n>/<bank>/diagnostics.json

## Behavior
- Run summaries are discovered dynamically from outputs/ and can be selected in the UI.
- Graceful fallback when optional comparison or round artifacts are missing.
- Warning/error messages are explicit when data is unavailable.

## Visuals Added
1. Federated Training Timeline
- Global weighted_accuracy by round.
- Global weighted_f1 by round (shown even when flat).
- Metric visibility controlled by checkboxes.

2. Client-wise Performance
- Per-client ROC-AUC trajectories across rounds.
- Per-client EER trajectories across rounds with lower-is-better emphasis.
- Divergence overlay for ROC-AUC to make client drift visible.

3. Security Signals
- Per-round security event counts.
- Per-round rejected update counts (zero values still displayed).

4. Local vs Global Comparison
- Bank selector to inspect bank-local trajectories.
- Per-round local train, validation, and test metrics vs round-global weighted metrics.
- Round selector for threshold and diagnostics JSON inspection when FL debug artifacts exist.

5. Presentation-grade Explicit Comparison
- Toggle: compare two selected runs.
- Side-by-side weighted_accuracy trajectory plots.
- Combined per-client ROC-AUC and EER charts with final-point delta callouts.

6. Round-by-round Inspection
- Expanders per round with:
  - Raw round JSON
  - Client breakdown table
  - Security signal table

## UX/KPI Additions
- Header title: Federated Learning + Security Monitoring Dashboard.
- KPI cards (st.metric): Final accuracy, best ROC-AUC per client, total security events.
- Color semantics used for trend interpretation:
  - Green = improvement
  - Red = degradation
  - Gray = stable

## Compatibility
- Plotly is preferred for interactivity.
- Streamlit native chart fallback is used when Plotly is unavailable.

## Notes
- Existing training/data pages were kept intact.
- New functionality is routed from sidebar option FL Security Monitoring.
- Verified with python -m py_compile on src/app/ui/streamlit_app.py.
