# HTTP Federated Learning API

- `src/app/api/main.py` exposes `/health` and includes the biometric FL router.
- `POST /fl/biometric/run` accepts typed two-bank biometric FL settings and delegates to `FederatedRunConfig` and `run_federated_training`.
- The request also accepts `split_seed`, `heldout_validation_fraction`, `max_validation_far`, `evaluate_test_each_round`, both bank target-user IDs, and simulated `secure_mode: "update_clip_noise"` for validation-only comparisons.
- `scripts/run_api.ps1` starts the API with uvicorn on port 8000.
- This is an API process boundary around the in-process Bank A/Bank B orchestrator, not production distributed networking or cryptographic secure aggregation.
- Validate local imports with the repository `src` path first if another installed `app` package shadows this project.