- If uv resolves shap 0.51.0 and tries to build numba 0.47.0 (numpy.distutils error), pin shap to <0.51.0 in pyproject.toml.
- Verified working combination on Windows/.venv Python 3.12.4: shap 0.49.1 with numba 0.65.1 via uv sync.

- If .venv reports "No module named pip", bootstrap with `python -m ensurepip --upgrade` before installing missing notebook/runtime packages like seaborn.

- On Windows environments with restricted execution policy, `scripts/run_streamlit.ps1` may fail with `PSSecurityException`; use `python -m streamlit run src/app/ui/streamlit_app.py --server.port 8501 --server.address 127.0.0.1` as a non-policy-dependent fallback.
