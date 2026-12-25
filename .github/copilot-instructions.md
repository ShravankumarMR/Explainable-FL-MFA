# GitHub Copilot Instructions

## Always-On Rules
1. Always read `.github/memory.md` at the start of every task before making suggestions or code changes.
2. If `.github/memory.md` references additional memory notes, review those files before proceeding.
3. Treat `.github/memory.md` as the primary source of persistent project instructions.
4. If new project conventions are introduced, update `.github/memory.md` (and linked memory notes) in the same task.

## Working Preference
- Memory-first workflow is mandatory for all tasks.

## Documentation Synchronization
- For every key change or feature that changes execution flow, update the persistent memory and all three execution guides in the same task:
	- `instruction_buometric.html`
	- `execution_instructions.html`
	- `execution_instructions.md`
- Keep commands, paths, defaults, output structures, and verification steps consistent across all three guides.
- Update `.github/memory.md` and the relevant linked note under `.github/memory/` when the change introduces or modifies a project convention.
- Before finishing, validate HTML parsing and verify that the guides describe the current workflow.
- If a guide is intentionally unchanged, state why in the final response.

## Federated Learning Initialization
- Use random initialization as the default and primary FL experiment baseline.
- Initialize Bank A and Bank B from the same server-created model state at round 1.
- Do not initialize the federation from a model trained only on Bank A or only on Bank B.
- Treat public-data pretraining as an optional comparison experiment, not as the default.
- Require an explicit `--pretrained-checkpoint` for transfer initialization; never silently discover an older bank or global checkpoint.
- Store random and pretrained comparison runs in distinct output roots and preserve `initialization_type` in their summaries.

## Biometric Test Center
- Compare random and pretrained runs using the same bank, user, and session whenever both artifacts exist.
- Display raw model score separately from validation-calibrated confidence; legacy artifacts without calibration use identity confidence and must be labeled accordingly.
