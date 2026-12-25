# Viva walkthrough (about 6 minutes)

1. **Setup (30 s).** "Three banks, each holding only its own users' keystroke timings. I am a new customer of Bank A only."
2. **Enrol (1 min).** Type `.tie5Roanl` + Enter 20 times (or use the pre-recorded persona). Point at the data-locality box: raw timings stay in Bank A.
3. **Before federation (30 s).** Verify at Bank B: "unknown identity" -- Bank B knows nothing about me.
4. **Federate (1 min).** Rounds 30, secagg on, sigma 0. Explain: each bank trains locally; only masked weight deltas are summed.
5. **Verify (1.5 min).** Bank A: ACCEPT. Bank B local-only: unknown. Bank B federated: recognised, but STEP-UP (MFA) because
   Bank B has no local template. "This is a risk-policy rule, not model doubt."
6. **Impostor (30 s).** Press *impostor types*: rejected at both banks.
7. **DP slider (1 min).** Raise sigma to 0.1, then 1.0, re-federate: recognition at Bank B drops (measured 23/30 -> 18/30 -> 3/30 on the persona). Privacy-utility trade-off.
8. **Explanations (30 s).** IG bars for local vs global model and their rank agreement.

## Likely examiner questions

- *Is the data truly not shared?* Only in simulation by construction; a real deployment needs a network boundary, authenticated channels and a vetted secure-aggregation protocol.
- *Why MFA if Bank B recognises me?* Policy: no local enrolment at this bank, so require a stronger factor and then create a local template.
- *Can weights leak my typing?* Yes (membership inference / inversion); DP and secagg reduce but do not eliminate it. Epsilon at small sigma is vacuous.
- *Does it scale to new users?* Closed-set head with spare slots; production would use metric-learning embeddings.
- *Why does it fail on another day?* Cross-session drift in keystroke dynamics; template adaptation is future work.
- *Impostor rate?* About 6/100 accepted at Bank A at threshold 0.5 in the persona test; threshold is adjustable.
