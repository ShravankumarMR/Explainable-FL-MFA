# Two-bank live keystroke demo

- Location: `demo/` (FastAPI backend `server.py`, logic `federation.py`, UI `static/index.html`, docs `README.md`, `VIVA_SCRIPT.md`). Reuses `thesis/code/fl_core.py` and `run_secagg.py` unmodified.
- Launch from repo root: `python -m uvicorn demo.server:app --port 8000`; tests `python demo\test_demo.py`, `python demo\check_capture.py`.
- Convention: raw timings only in Bank A's store; only weight deltas are shared; step-up at Bank B is a policy rule (`NEW_PATTERN_NO_LOCAL_TEMPLATE`), never presented as model uncertainty. Report only measured numbers; state the single-process and closed-set (54 slots) limits.
- Does not touch `dissertation/Dissertation.docx`. `demo/state/` is a git-ignored cache.
