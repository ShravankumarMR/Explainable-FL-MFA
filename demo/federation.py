"""Two-bank federated keystroke demo: banks, training, verification, policy.

Reuses the dissertation code (thesis/code/fl_core.py, run_secagg.py). Everything runs on
CPU in one process; the *only* thing a Bank hands to the federation is a weight update.
"""
import os
import sys
import threading

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "thesis", "code"))
import fl_core as F  # noqa: E402
import run_secagg as SA  # noqa: E402

STATE_DIR = os.path.join(HERE, "state")
N_BANK_USERS = 50                  # CMU subjects distributed over the three banks
ME = N_BANK_USERS                  # output slot reserved for the live demo person
N_SLOTS = N_BANK_USERS + 4         # slot 50 = "me" + 3 spare slots (closed-set limit, see README)
THRESHOLD = 0.5                    # accept when P(claimed identity) >= THRESHOLD
CLIP = 1.0
BASE_ROUNDS, LOCAL_EPOCHS, LR, BATCH = 40, 2, 0.05, 64
OVERSAMPLE_TO = 150                # enrolment typings are repeated up to this many rows


class Bank:
    """Holds raw timings privately; exposes only model updates and scores."""

    def __init__(self, name, X, y):
        self.name, self._X, self._y = name, X, y
        self.enrolled = None            # raw enrolment typings (Bank A only)

    def _data(self):
        X, y = self._X, self._y
        if self.enrolled is not None:
            reps = int(np.ceil(OVERSAMPLE_TO / len(self.enrolled)))
            E = self.enrolled.repeat(reps, 1)
            X = torch.cat([X, E])
            y = torch.cat([y, torch.full((len(E),), ME, dtype=torch.long)])
        return X, y

    def local_update(self, gvec, seed):
        """Train from the broadcast weights; return only the weight delta."""
        m = F.make_model(31, N_SLOTS)
        F.set_vec(m, gvec)
        X, y = self._data()
        F.train_local(m, X, y, LOCAL_EPOCHS, LR, BATCH, torch.Generator().manual_seed(seed))
        return F.get_vec(m) - gvec

    def train_local_only(self, epochs, seed):
        torch.manual_seed(seed)
        m = F.make_model(31, N_SLOTS)
        X, y = self._data()
        F.train_local(m, X, y, epochs, LR, BATCH, torch.Generator().manual_seed(seed))
        return m


class Demo:
    def __init__(self):
        self.lock = threading.Lock()
        X, y, split, self.feat_cols, n = F.load_data()
        self.persona = n - 1                                   # held out of every bank
        groups = np.array_split(np.random.RandomState(7).permutation(N_BANK_USERS), 3)
        tr = split == 0
        ref = tr & (y != self.persona)
        self.mu, self.sd = X[ref].mean(0), X[ref].std(0) + 1e-6
        Z = ((X - self.mu) / self.sd).astype(np.float32)
        self.Z, self.y, self.split = Z, y, split
        self.banks = []
        for name, g in zip("ABC", groups):
            m = tr & np.isin(y, g)
            self.banks.append(Bank(name, torch.tensor(Z[m]), torch.tensor(y[m])))
        self.group_of = {int(u): "ABC"[i] for i, g in enumerate(groups) for u in g}
        self.base = self.local_B = self.local_A = self.glob = self.fed_info = None
        self.rng = np.random.RandomState(11)

    # ------------------------------------------------------------ helpers
    def z(self, raw):
        return torch.tensor(((np.asarray(raw, dtype=np.float32) - self.mu) / self.sd)[None].astype(np.float32))

    def _model(self, vec=None):
        m = F.make_model(31, N_SLOTS)
        if vec is not None:
            F.set_vec(m, vec)
        return m

    # ------------------------------------------------------------ base state
    def prepare(self, force=False):
        """Pre-demo state: global model trained federatedly on the three banks (no 'me')."""
        os.makedirs(STATE_DIR, exist_ok=True)
        pb, pl = os.path.join(STATE_DIR, "base.pt"), os.path.join(STATE_DIR, "bankB_local.pt")
        if os.path.exists(pb) and os.path.exists(pl) and not force:
            self.base, self.local_B = torch.load(pb), self._model(torch.load(pl))
            return "loaded"
        torch.manual_seed(1)
        gvec = F.get_vec(F.make_model(31, N_SLOTS))
        for r in range(BASE_ROUNDS):
            gvec, _ = self._round(gvec, r, 0.0, False)
        self.base = gvec
        self.local_B = self.banks[1].train_local_only(BASE_ROUNDS * LOCAL_EPOCHS, 3)
        torch.save(self.base, pb)
        torch.save(F.get_vec(self.local_B), pl)
        return "trained"

    # ------------------------------------------------------------ federation
    def _round(self, gvec, rnd, sigma, secagg):
        K = len(self.banks)
        deltas = []
        for i, b in enumerate(self.banks):
            d = b.local_update(gvec, 1000 * rnd + i)
            if sigma > 0:
                d = d * min(1.0, CLIP / (torch.linalg.norm(d).item() + 1e-12))
                g = torch.Generator().manual_seed(7919 * rnd + i)
                d = d + torch.randn(d.shape, generator=g) * sigma * CLIP / np.sqrt(K)  # per-client noise share
            deltas.append(d / K)
        info = {"bytes_per_bank": int(deltas[0].numel() * 4)}
        if secagg:
            msgs = {c: SA.client_message(deltas[c], c, K, 5, rnd) for c in range(K)}
            tot = SA.server_sum(msgs, list(range(K)), K, 5, rnd)
            info["secagg_max_error"] = float((tot - sum(deltas)).abs().max())
            info["masked_corr"] = float(np.corrcoef(msgs[0].astype(np.float64),
                                                    SA.quantise(deltas[0]).astype(np.float64))[0, 1])
        else:
            tot = sum(deltas)
        return gvec + tot, info

    def federate(self, sigma=0.0, secagg=False, rounds=30):
        if self.banks[0].enrolled is None:
            raise ValueError("enrol first")
        self.local_A = self.banks[0].train_local_only(BASE_ROUNDS * LOCAL_EPOCHS, 5)
        gvec, infos = self.base.clone(), []
        for r in range(rounds):
            gvec, inf = self._round(gvec, 100 + r, sigma, secagg)
            infos.append(inf)
        self.glob = self._model(gvec)
        self.fed_info = dict(
            sigma=sigma, rounds=rounds, secagg=secagg,
            epsilon=F.dp_epsilon(sigma, rounds) if sigma > 0 else None, delta=1e-5 if sigma > 0 else None,
            bytes_weights_per_bank=rounds * infos[0]["bytes_per_bank"],
            bytes_raw_leaving_bank_a=0,
            raw_bytes_stored_in_bank_a=int(self.banks[0].enrolled.numel() * 4),
            secagg_max_error=max(i["secagg_max_error"] for i in infos) if secagg else None,
            masked_corr=float(np.mean([i["masked_corr"] for i in infos])) if secagg else None)
        return self.fed_info

    # ------------------------------------------------------------ enrolment
    def enrol(self, samples):
        S = np.asarray(samples, dtype=np.float32)
        if S.ndim != 2 or S.shape[1] != 31 or len(S) < 5:
            raise ValueError("need at least 5 typings of 31 timings")
        self.banks[0].enrolled = torch.tensor(((S - self.mu) / self.sd).astype(np.float32))
        self.local_A = self.glob = self.fed_info = None
        return {"n": len(S)}

    def reset(self):
        self.banks[0].enrolled = None
        self.local_A = self.glob = self.fed_info = None

    # ------------------------------------------------------------ verification
    @staticmethod
    def _p(model, x):
        return None if model is None else float(F.probs(model, x)[0, ME])

    def _explain(self, model, x):
        a = F.integrated_gradients(model, x, torch.tensor([ME]))[0].numpy()
        top = np.argsort(-np.abs(a))[:6]
        return [{"feature": self.feat_cols[i], "attr": float(a[i])} for i in top], a

    def verify(self, raw, threshold=THRESHOLD):
        x = self.z(raw)
        enrolled = self.banks[0].enrolled is not None
        pA, pG, pB = self._p(self.local_A, x), self._p(self.glob, x), self._p(self.local_B, x)
        out = {"threshold": threshold, "federated": self.glob is not None}
        if not (enrolled and self.local_A is not None):
            a_dec = "N/A"
        else:
            a_dec = "ACCEPT" if pA >= threshold else "REJECT"
        out["bank_a"] = {
            "has_local_template": enrolled, "local_score": pA, "federated_score": pG, "decision": a_dec,
            "reason": {"ACCEPT": "Bank A's own model recognises the enrolled customer and a template is on file: low friction.",
                       "REJECT": "Score for the claimed identity is below the threshold.",
                       "N/A": "Enrol and run the federated rounds first."}[a_dec]}
        if pG is None:
            b_dec, b_reason = "N/A", "Run the federated rounds first."
        elif pG >= threshold:
            b_dec = "STEP-UP (MFA)"
            b_reason = ("The global model recognises the pattern as the enrolled customer, but Bank B holds no local "
                        "template for this identity. Risk-policy rule NEW_PATTERN_NO_LOCAL_TEMPLATE -> MFA. "
                        "This is a policy rule, not model uncertainty.")
        else:
            b_dec, b_reason = "REJECT", "Neither Bank B's own model nor the global model matches the claimed identity."
        out["bank_b"] = {"has_local_template": False, "local_score": pB, "federated_score": pG,
                         "decision": b_dec, "reason": b_reason,
                         "local_only_verdict": "unknown identity" if pB < threshold else "recognised"}
        if self.glob is not None and self.local_A is not None:
            from scipy.stats import spearmanr
            ea, va = self._explain(self.local_A, x)
            eg, vg = self._explain(self.glob, x)
            out["explanations"] = {"bank_a_local": ea, "global_model": eg,
                                   "rank_agreement": float(spearmanr(np.abs(va), np.abs(vg))[0]),
                                   "method": "Integrated Gradients, target = claimed identity"}
        return out

    # ------------------------------------------------------------ recorded samples
    def _raw(self, user, sess):
        return self.Z[(self.y == user) & (self.split == sess)] * self.sd + self.mu

    def persona_enrolment(self, n=20):
        return self._raw(self.persona, 2)[:n].tolist()

    def persona_genuine(self, n_enrol=20):
        R = self._raw(self.persona, 2)[n_enrol:]
        return R[self.rng.randint(len(R))].tolist()

    def impostor(self, bank=None):
        pool = [u for u in range(N_BANK_USERS) if bank is None or self.group_of[u] == bank]
        u = int(self.rng.choice(pool))
        R = self._raw(u, 2)
        return {"sample": R[self.rng.randint(len(R))].tolist(), "cmu_user_index": u, "home_bank": self.group_of[u]}
