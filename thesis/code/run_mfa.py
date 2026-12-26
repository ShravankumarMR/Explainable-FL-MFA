"""Risk-based MFA policy simulation on top of federated keystroke scores.
The context signals are SYNTHETIC (documented generator below); only the
keystroke scores come from real models."""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "results")
P_PASS_OTP_IMP, P_PASS_OTP_GEN = 0.05, 0.98


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def build(M, y, rng):
    n = len(y)
    other = np.array([rng.choice(np.where(y != y[i])[0]) for i in range(n)])
    s_gen = M[np.arange(n), y]
    s_imp = M[other, y]
    s = np.r_[s_gen, s_imp]
    lab = np.r_[np.ones(n), np.zeros(n)]
    g, im = lab == 1, lab == 0
    ctx = np.zeros((2 * n, 4))
    ctx[g, 0] = rng.rand(n) < 0.08
    ctx[im, 0] = rng.rand(n) < 0.65
    ctx[g, 1] = rng.rand(n) < 0.03
    ctx[im, 1] = rng.rand(n) < 0.35
    ctx[g, 2] = rng.rand(n) < 0.15
    ctx[im, 2] = rng.rand(n) < 0.30
    ctx[g, 3] = rng.beta(2, 8, n)
    ctx[im, 3] = rng.beta(5, 5, n)
    return logit(s), ctx, lab


def rates(decision, lab):
    g, im = lab == 1, lab == 0
    allow_g, allow_i = (decision[g] == 0).mean(), (decision[im] == 0).mean()
    step_g, step_i = (decision[g] == 1).mean(), (decision[im] == 1).mean()
    deny_g = (decision[g] == 2).mean()
    return {"genuine_allow": allow_g, "genuine_stepup": step_g, "genuine_deny": deny_g,
            "genuine_final_reject": deny_g + step_g * (1 - P_PASS_OTP_GEN),
            "attack_success": allow_i + step_i * P_PASS_OTP_IMP,
            "impostor_allow": allow_i}


def one(sd, model):
    d = np.load(os.path.join(OUT, f"scores_seed{sd}.npz"))
    rng = np.random.RandomState(sd)
    sv, cv, lv = build(d[f"{model}_val"], d["yva"], rng)
    st, ct, lt = build(d[f"{model}_test"], d["yte"], rng)
    out = {}
    # A: keystroke only, binary at validation-EER-like threshold
    thr = np.quantile(sv[lv == 1], 0.07)
    out["keystroke_only"] = rates(np.where(st >= thr, 0, 2), lt)
    # B: context only
    lrc = LogisticRegression(max_iter=500).fit(cv, lv)
    pc_v, pc_t = lrc.decision_function(cv), lrc.decision_function(ct)
    thr = np.quantile(pc_v[lv == 1], 0.07)
    out["context_only"] = rates(np.where(pc_t >= thr, 0, 2), lt)
    # C: fused, binary
    Fv, Ft = np.c_[sv, cv], np.c_[st, ct]
    lrf = LogisticRegression(max_iter=500).fit(Fv, lv)
    fv, ft = lrf.decision_function(Fv), lrf.decision_function(Ft)
    thr = np.quantile(fv[lv == 1], 0.07)
    out["fused_binary"] = rates(np.where(ft >= thr, 0, 2), lt)
    # D: fused, three-way risk-based MFA
    t_allow = np.quantile(fv[lv == 0], 0.995)       # <=0.5% impostors allowed (val)
    t_deny = np.quantile(fv[lv == 1], 0.02)         # <=2% genuine denied (val)
    dec = np.where(ft >= t_allow, 0, np.where(ft < t_deny, 2, 1))
    out["fused_risk_based_mfa"] = rates(dec, lt)
    return out


if __name__ == "__main__":
    res = {}
    for model in ["fedavg", "local", "centralised"]:
        per = [one(sd, model) for sd in range(5)]
        res[model] = {pol: {k: [p[pol][k] for p in per] for k in per[0][pol]}
                      for pol in per[0]}
    json.dump(res, open(os.path.join(OUT, "mfa.json"), "w"))
    for m in res:
        print(m)
        for pol, v in res[m].items():
            print(" ", pol, {k: round(float(np.mean(x)), 4) for k, x in v.items()})
