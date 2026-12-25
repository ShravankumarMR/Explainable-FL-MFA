# Two-bank keystroke demo: knowledge without data

**Is it a good idea?** Yes, as a demonstration of cross-bank *knowledge transfer* plus a *risk policy*:
you type at Bank A, Bank B never sees your timings, yet after a few federated rounds Bank B's global model
recognises your rhythm. Bank B still has no local template for you, so its policy flags a new pattern and
asks for MFA step-up. Be careful to present that step-up as a policy rule, not as model uncertainty
(the demo UI labels it `NEW_PATTERN_NO_LOCAL_TEMPLATE`).

## Setup and launch (CPU only, offline)

```powershell
pip install -r demo\requirements.txt
python thesis\code\get_data.py          # fetches thesis\data\cmu.csv (git-ignored) if missing
python -m uvicorn demo.server:app --port 8000   # run from the repository root
```

Open http://127.0.0.1:8000. First start trains and caches a base model (~30 s, `demo/state/`, git-ignored).
Checks: `python demo\test_demo.py` (end-to-end API test) and `python demo\check_capture.py`
(page script parses; browser feature formula reproduces a CMU row).

## Flow

1. **Enrol at Bank A**: type `.tie5Roanl` + Enter 20 times (or press *Use pre-recorded persona*).
   Raw H/DD/UD timings (31 features, CMU layout) are stored only in Bank A's store.
2. **Federate**: Bank A, Bank B and Bank C each train on their own data; only weight deltas are shared
   (optional DP clipping+Gaussian noise, optional secure-aggregation simulation, default 30 rounds, ~25 s).
3. **Verify** at both banks (live typing, pre-recorded genuine, or *impostor types*):
   - Bank A local model: ACCEPT (low friction).
   - Bank B local-only model: "unknown identity" (it never saw you).
   - Bank B federated model: recognised, but policy says no local template -> **STEP-UP (MFA)**; never auto-accept.
4. **DP slider** (sigma 0 ... 1) shows the privacy-utility trade-off live. Explanation bars are
   Integrated Gradients for the "me" class on the local and global model, with their Spearman agreement.

## Architecture

```
Bank A raw timings --(stay here)--> local training --> weight delta (clipped, noised, masked) --> server sum
Bank B, Bank C   same, on their own users                                                     --> global model
Bank B verifies using the global model + its own policy; no raw data crosses banks.
```

## Measured results (persona test, `test_demo.py` setup; 30 federated rounds, secagg on)

Persona = a held-out CMU subject (not in any bank); 20 enrolment typings.

| Condition | Genuine (30 trials) | Impostor (100 trials) |
|---|---|---|
| sigma 0 | Bank A ACCEPT 25/30; Bank B STEP-UP 23/30 | Bank A accepted 6/100; Bank B non-reject 0/100 |
| sigma 0.1 (eps ~ 1765) | Bank B step-up 18/30 | not measured |
| sigma 1.0 (eps ~ 41) | Bank B step-up 3/30 | not measured |

Bank B local-only called every genuine sample "unknown identity". Secure-aggregation max error < 1e-3.
These numbers come from a single run on the pre-recorded persona, not from live browser typing; no confidence intervals.

## Honest caveats (say these out loud)

- **Single-process simulation.** "Raw data never leaves Bank A" holds by construction of the code
  (`bytes_raw_leaving_bank_a` is 0 because only deltas are returned), not through a real network boundary.
- **Closed set.** The classifier has 54 output slots: 50 bank users, slot 50 = "me", 3 spare. Adding more than
  four new identities needs retraining a larger head.
- **The step-up is a policy rule**, not model uncertainty.
- **Cross-session drift.** Verifying a different day/session scored ~0.01 in exploration; enrol and verify in one sitting.
- **Privacy.** Small sigma gives a vacuous epsilon (client-level, no subsampling, delta 1e-5). Weight updates can still leak
  membership; DP lowers that risk but also lowers recognition. The base model is trained without DP.
- **Impostors** are other enrolled bank users (closed-set), ~6% accepted at Bank A at threshold 0.5.
- **Live typing** differs from the CMU hardware/capture; Shift+R timing is approximated, so live scores may be lower.
  Use the pre-recorded fallback if live capture misbehaves. Live browser capture has not been run by an actual typist in this build.
- Explanation agreement is a simple per-sample Spearman rank correlation, not the thesis CCEC metric.
