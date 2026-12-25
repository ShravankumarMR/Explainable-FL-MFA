# M.Tech dissertation pipeline (thesis/)

- Topic: Explainable Federated Learning for Privacy-Preserving MFA, on the public CMU keystroke benchmark (51 users, 31 features), 5 user-disjoint clients, CPU only. Separate from the mouse-dynamics pipeline.
- Code: `thesis/code/` (`fl_core.py`, `run_main.py`, `run_secagg.py`, `run_mfa.py`, `run_ablation.py`, `run_peruser.py`, `report.py`, `build_docx.py`, `measure_pdf.py`, `validate_docx.py`, `refs.py`). Text: `thesis/text/`. Results: `thesis/results/`. Figures: `thesis/figures/`.
- Deliverables: `dissertation/Dissertation.docx` and `.pdf` (VNIT template: A4, margins 1/1.25/1.5/0.8 in, TNR, 1.5 spacing).
- Build is two-pass: build, convert to PDF with LibreOffice, `measure_pdf.py` writes `build/pages.json`, rebuild so Index and lists carry page numbers.
- Convention: every number in tables comes from `results/summary.json` or `results/peruser.json`; never type results by hand. Cross-references use `@tab:` / `@fig:` and `{key}` citations.
- Novelties claimed (to the author's knowledge): CCEC, ECFS, explanation behaviour under DP, cross-seed stability, uniform trial-matrix protocol, joint harness, federated-score MFA on synthetic context, documented negative results, secure aggregation with dropout simulation.
- Caveats: closed-set protocol, 5 clients, simulated secure aggregation, synthetic MFA context; Turnitin / AI-detector scores were not measured.
- Verification: `python code\validate_docx.py` (body pages 62, 36 references at last build).
