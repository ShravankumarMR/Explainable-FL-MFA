"""Aggregate raw results into figures (PNG) and summary.json for the thesis."""
import glob, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from sklearn.metrics import roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
COL = {"centralised": "#444444", "local": "#c0392b", "fedavg": "#2471a3", "fedprox": "#1e8449"}
NAMES = {"centralised": "Centralised", "local": "Local-only", "fedavg": "FedAvg", "fedprox": "FedProx"}


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0
    return float(x.mean()), float(h)


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, name + ".png"), dpi=200)
    plt.close()


runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(RES, "main_seed*.json")))]
NS = len(runs)
methods = ["centralised", "local", "fedavg", "fedprox"]
dp_keys = sorted([k for k in runs[0] if k.startswith("dp_sigma")], key=lambda k: float(k.split("_")[-1]))
S = {"n_seeds": NS}


def col(m, k, sub=None):
    return [(r[m][sub][k] if sub else r[m][k]) for r in runs]


# ---- main table
S["main"] = {}
for m in methods + dp_keys:
    d = {}
    for k in ["eer", "far", "frr", "eer_pooled"]:
        d[k] = ci(col(m, k))
    if runs[0][m].get("acc_id") is not None:
        d["acc_id"] = ci(col(m, "acc_id"))
    for k in ["ccec", "fidelity_gain", "ecfs", "delta_top", "delta_rand", "ig_completeness_err"]:
        d[k] = ci(col(m, k, "explain"))
    if "epsilon" in runs[0][m]:
        d["epsilon"] = runs[0][m]["epsilon"]
    S["main"][m] = d
S["eer_raw"] = {m: col(m, "eer") for m in methods + dp_keys}
S["tests"] = {}
for a, b in [("fedavg", "local"), ("fedavg", "centralised"), ("fedprox", "fedavg"), ("fedprox", "local")]:
    x, y = np.array(col(a, "eer")), np.array(col(b, "eer"))
    S["tests"][f"{a}_vs_{b}"] = {"mean_diff": float((x - y).mean()),
                                 "ci": ci(x - y), "t_p": float(stats.ttest_rel(x, y).pvalue),
                                 "wilcoxon_p": float(stats.wilcoxon(x, y).pvalue) if NS >= 5 else None}
for a, b in [("fedavg", "local"), ("fedprox", "fedavg")]:
    x, y = np.array(col(a, "ccec", "explain")), np.array(col(b, "ccec", "explain"))
    S["tests"][f"ccec_{a}_vs_{b}"] = {"mean_diff": float((x - y).mean()),
                                      "t_p": float(stats.ttest_rel(x, y).pvalue)}

# per-client EER spread (seed-averaged)
S["per_client_eer"] = {m: [float(np.mean([r[m]["eer_per_client"][c] for r in runs])) for c in range(5)]
                       for m in methods}
# seed stability of global importance vectors
S["seed_stability"] = {}
for m in methods + ["dp_sigma_0.1", "dp_sigma_1.0"]:
    if m not in runs[0]:
        continue
    vs = [np.array(r[m]["explain"]["global_importance"]) for r in runs]
    pr = [stats.spearmanr(vs[i], vs[j])[0] for i in range(NS) for j in range(i + 1, NS)]
    S["seed_stability"][m] = ci(pr)

fn = [c for c in json.load(open(os.path.join(HERE, "..", "results", "features.json")))]
types = np.array([f.split(".")[0] for f in fn])
S["feature_group_importance"] = {}
for m in methods:
    v = np.mean([r[m]["explain"]["global_importance"] for r in runs], 0)
    S["feature_group_importance"][m] = {t: float(v[types == t].sum()) for t in ["H", "DD", "UD"]}
vfa = np.mean([r["fedavg"]["explain"]["global_importance"] for r in runs], 0)
order = np.argsort(-vfa)[:8]
S["top_features_fedavg"] = [(fn[i], float(vfa[i])) for i in order]

# ---- figures
# 1 EER by method
fig, ax = plt.subplots(figsize=(6, 3.4))
xs = np.arange(len(methods))
for i, m in enumerate(methods):
    mu, h = S["main"][m]["eer"]
    ax.bar(i, mu * 100, yerr=h * 100, color=COL[m], capsize=4)
    ax.text(i, mu * 100 + h * 100 + 0.2, f"{mu*100:.2f}", ha="center", fontsize=9)
ax.set_xticks(xs); ax.set_xticklabels([NAMES[m] for m in methods]); ax.set_ylabel("EER (%)")
save("fig_eer_methods")

# 2 convergence
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for m, c in [("fedavg", COL["fedavg"]), ("fedprox", COL["fedprox"]), ("dp_sigma_0.03", "#d68910"),
             ("dp_sigma_0.3", "#7d3c98")]:
    cur = np.mean([r[m]["curve"] for r in runs], 0) * 100
    ax.plot(np.arange(1, len(cur) + 1), cur, label=NAMES.get(m, m.replace("dp_sigma_", "DP $\\sigma$=")), color=c)
ax.axhline(S["main"]["centralised"]["acc_id"][0] * 100, ls="--", color="k", label="Centralised")
ax.set_xlabel("Communication round"); ax.set_ylabel("Test identification accuracy (%)")
ax.legend(fontsize=8); save("fig_convergence")

# 3 DET
fig, ax = plt.subplots(figsize=(4.8, 4.2))
d = np.load(os.path.join(RES, "scores_seed0.npz"))
yt = d["yte"]
for m in methods:
    M = d[f"{m}_test"]
    g = np.concatenate([M[yt == k, k] for k in range(M.shape[1])])
    im = np.concatenate([M[yt != k, k] for k in range(M.shape[1])])
    f, t, _ = roc_curve(np.r_[np.ones(len(g)), np.zeros(len(im))], np.r_[g, im])
    ax.plot(f * 100, (1 - t) * 100, label=NAMES[m], color=COL[m])
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.05, 60); ax.set_ylim(0.5, 100)
ax.set_xlabel("FAR (%)"); ax.set_ylabel("FRR (%)"); ax.legend(fontsize=8); save("fig_det")

# 4 privacy-utility
fig, ax = plt.subplots(figsize=(6.2, 3.6))
labs, mu_, hh = [], [], []
for k in dp_keys:
    s = float(k.split("_")[-1]); e = S["main"][k]["epsilon"]
    labs.append(f"$\\sigma$={s:g}\n" + ("$\\varepsilon$=$\\infty$" if e == float("inf") else f"$\\varepsilon$={e:.3g}"))
    mu_.append(S["main"][k]["eer"][0] * 100); hh.append(S["main"][k]["eer"][1] * 100)
ax.errorbar(range(len(dp_keys)), mu_, yerr=hh, marker="o", capsize=3, color="#2471a3")
ax.axhline(S["main"]["fedavg"]["eer"][0] * 100, ls=":", color="k", label="FedAvg (no clipping)")
ax.axhline(S["main"]["local"]["eer"][0] * 100, ls="--", color=COL["local"], label="Local-only")
ax.set_xticks(range(len(dp_keys))); ax.set_xticklabels(labs, fontsize=8)
ax.set_ylabel("EER (%)"); ax.legend(fontsize=8); save("fig_privacy_utility")

# 5 ablations
ab_path = os.path.join(RES, "ablation.json")
if os.path.exists(ab_path):
    ab = json.load(open(ab_path)); S["ablation"] = {}
    fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
    for key, ax, xl in [("mu", axs[0], "FedProx $\\mu$"), ("local_epochs", axs[1], "Local epochs per round")]:
        ks = list(ab[key].keys()); S["ablation"][key] = {}
        for met, c in [("eer", "#2471a3"), ("ccec", "#1e8449")]:
            vals = [ci([e[met] for e in ab[key][k]]) for k in ks]
            for k, v in zip(ks, vals):
                S["ablation"][key].setdefault(k, {})[met] = v
            ax2 = ax if met == "eer" else ax.twinx()
            ax2.errorbar(range(len(ks)), [v[0] * (100 if met == "eer" else 1) for v in vals],
                         yerr=[v[1] * (100 if met == "eer" else 1) for v in vals], marker="o", color=c, capsize=3)
            ax2.set_ylabel("EER (%)" if met == "eer" else "CCEC", color=c)
            if met == "ccec":
                ax2.grid(False)
        ax.set_xticks(range(len(ks))); ax.set_xticklabels(ks); ax.set_xlabel(xl)
    ax = axs[2]; Ks = list(ab["clients"].keys()); S["ablation"]["clients"] = {}
    for m, c in [("fedavg", COL["fedavg"]), ("fedprox", COL["fedprox"]), ("local", COL["local"])]:
        vals = [ci([e["eer"] for e in ab["clients"][k][m]]) for k in Ks]
        for k, v in zip(Ks, vals):
            S["ablation"]["clients"].setdefault(k, {})[m] = v
        ax.errorbar(range(len(Ks)), [v[0] * 100 for v in vals], yerr=[v[1] * 100 for v in vals],
                    marker="o", capsize=3, color=c, label=NAMES[m])
    ax.set_xticks(range(len(Ks))); ax.set_xticklabels(Ks); ax.set_xlabel("Number of clients $K$")
    ax.set_ylabel("EER (%)"); ax.legend(fontsize=8)
    save("fig_ablation")

# 6 importance heatmap
fig, axs = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
for ax, m in zip(axs, ["fedavg", "local"]):
    H = np.array(runs[0][m]["explain"]["client_importance"])
    im = ax.imshow(H, aspect="auto", cmap="viridis")
    ax.set_title(NAMES[m], fontsize=10); ax.set_xlabel("Feature index"); ax.grid(False)
axs[0].set_ylabel("Client")
fig.colorbar(im, ax=axs, fraction=0.02)
plt.savefig(os.path.join(FIG, "fig_importance_heatmap.png"), dpi=200, bbox_inches="tight"); plt.close()

# 7 explanation metrics
fig, axs = plt.subplots(1, 3, figsize=(10, 3.2))
ms = methods + ["dp_sigma_0.1", "dp_sigma_1.0"]
lab = [NAMES.get(m, m.replace("dp_sigma_", "DP $\\sigma$=")) for m in ms]
for ax, (k, t) in zip(axs, [("ccec", "CCEC"), ("fidelity_gain", "Fidelity gain"), ("ecfs", "ECFS")]):
    v = [S["main"][m][k][0] for m in ms]; h = [S["main"][m][k][1] for m in ms]
    ax.bar(range(len(ms)), v, yerr=h, capsize=3, color=[COL.get(m, "#d68910") for m in ms])
    ax.set_xticks(range(len(ms))); ax.set_xticklabels(lab, rotation=40, ha="right", fontsize=8); ax.set_title(t)
save("fig_explain_metrics")

# 8 feature groups
fig, ax = plt.subplots(figsize=(6, 3.4))
w = 0.2
for i, m in enumerate(methods):
    ax.bar(np.arange(3) + i * w, [S["feature_group_importance"][m][t] for t in ["H", "DD", "UD"]], w,
           label=NAMES[m], color=COL[m])
ax.set_xticks(np.arange(3) + 1.5 * w); ax.set_xticklabels(["Hold (H)", "Down-down (DD)", "Up-down (UD)"])
ax.set_ylabel("Share of attribution mass"); ax.legend(fontsize=8); save("fig_feature_groups")

# 9 secure aggregation
sp = os.path.join(RES, "secagg.json")
if os.path.exists(sp):
    sa = json.load(open(sp)); S["secagg"] = {}
    for name in ["secagg", "secagg_dropout20"]:
        S["secagg"][name] = {k: ci([sa[s][name][k] for s in sa]) for k in
                             ["eer", "max_abs_error", "mask_time_s", "server_time_s", "masked_vs_plain_corr"]}
    ref = [S["main"]["fedavg"]["eer"][0]]
    fig, ax = plt.subplots(figsize=(5, 3.2))
    names = ["FedAvg", "SecAgg", "SecAgg 20% drop"]
    vals = [S["main"]["fedavg"]["eer"], S["secagg"]["secagg"]["eer"], S["secagg"]["secagg_dropout20"]["eer"]]
    ax.bar(range(3), [v[0] * 100 for v in vals], yerr=[v[1] * 100 for v in vals], capsize=4,
           color=["#2471a3", "#5dade2", "#85c1e9"])
    ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_ylabel("EER (%)")
    save("fig_secagg")

# 10 MFA
mp = os.path.join(RES, "mfa.json")
if os.path.exists(mp):
    mf = json.load(open(mp)); S["mfa"] = {}
    for m in mf:
        S["mfa"][m] = {pol: {k: ci(v) for k, v in d.items()} for pol, d in mf[m].items()}
    pols = list(mf["fedavg"].keys())
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.3))
    for ax, k, t in [(axs[0], "attack_success", "Attack success rate"),
                     (axs[1], "genuine_final_reject", "Genuine final rejection rate")]:
        for i, m in enumerate(["local", "fedavg", "centralised"]):
            v = [S["mfa"][m][p][k] for p in pols]
            ax.bar(np.arange(len(pols)) + i * 0.27, [x[0] * 100 for x in v], 0.27,
                   yerr=[x[1] * 100 for x in v], capsize=2, label=NAMES[m], color=COL[m])
        ax.set_xticks(np.arange(len(pols)) + 0.27)
        ax.set_xticklabels([p.replace("_", "\n") for p in pols], fontsize=7)
        ax.set_ylabel(t + " (%)"); ax.legend(fontsize=7)
    save("fig_mfa")

# 11 communication
P = 31 * 128 + 128 + 128 * 64 + 64 + 64 * 51 + 51
Ntr = 51 * 300
S["comm"] = {"n_params": P,
             "fl_total_MB": 2 * P * 4 * 5 * 40 / 1e6,
             "fl_per_round_MB": 2 * P * 4 * 5 / 1e6,
             "central_upload_MB": Ntr * 31 * 4 / 1e6,
             "secagg_total_MB": 2 * P * 4 * 5 * 40 / 1e6 + 5 * 4 * 32 * 40 / 1e6}
fig, ax = plt.subplots(figsize=(5.2, 3.2))
v = [S["comm"]["central_upload_MB"], S["comm"]["fl_total_MB"], S["comm"]["secagg_total_MB"]]
ax.bar(range(3), v, color=["#444444", "#2471a3", "#5dade2"])
for i, x in enumerate(v):
    ax.text(i, x, f"{x:.1f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(range(3)); ax.set_xticklabels(["Centralised\n(raw upload)", "FedAvg\n(40 rounds)", "SecAgg\n(40 rounds)"])
ax.set_ylabel("Traffic (MB)"); save("fig_comm")


# 12/13 diagrams
def boxes(name, items, arrows, size=(9, 4.2)):
    fig, ax = plt.subplots(figsize=size)
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")
    for (x, y, w, h, t, c) in items:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="k", lw=0.8))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
    for (x1, y1, x2, y2) in arrows:
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1))
    plt.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches="tight"); plt.close()


cl = "#d6eaf8"; sv = "#fdebd0"; ex = "#d5f5e3"; pol = "#f5b7b1"
items = []
for i in range(3):
    y = 3.3 - i * 1.35
    items.append((0.2, y, 2.3, 1.0, f"Client {i+1} (bank / device)\nprivate keystroke data\nlocal training (SGD / prox)", cl))
    items.append((2.9, y, 1.7, 1.0, "Clip + noise\nSecAgg masking", pol))
items.append((5.2, 1.7, 2.0, 1.6, "Server\nsecure sum\nglobal model update", sv))
items.append((7.7, 3.2, 2.1, 1.1, "Per-client\nIntegrated Gradients", ex))
items.append((7.7, 1.9, 2.1, 1.0, "CCEC / fidelity\nECFS metrics", ex))
items.append((7.7, 0.4, 2.1, 1.1, "Risk-based MFA\nallow / step-up / deny", pol))
arrows = [(2.5, 3.8, 2.9, 3.8), (2.5, 2.45, 2.9, 2.45), (2.5, 1.1, 2.9, 1.1),
          (4.6, 3.8, 5.2, 2.8), (4.6, 2.45, 5.2, 2.5), (4.6, 1.1, 5.2, 2.2),
          (7.2, 2.7, 7.7, 3.6), (7.2, 2.4, 7.7, 2.4), (7.2, 2.1, 7.7, 1.0), (8.75, 3.2, 8.75, 2.9)]
boxes("fig_framework", items, arrows)
items = [(0.1, 1.8, 1.6, 1.2, "CMU keystroke\n51 users x 400\n31 timing features", cl),
         (2.0, 1.8, 1.6, 1.2, "Session split\n1-6 train\n7 val, 8 test", cl),
         (3.9, 1.8, 1.6, 1.2, "User-disjoint\nclient partition\n(K clients)", cl),
         (5.8, 1.8, 1.6, 1.2, "FL training\nFedAvg / FedProx\n+ DP + SecAgg", sv),
         (7.7, 3.0, 2.0, 1.1, "Verification\nEER / FAR / FRR", ex),
         (7.7, 1.7, 2.0, 1.1, "Explanation\nCCEC / ECFS", ex),
         (7.7, 0.4, 2.0, 1.1, "MFA policy\nsimulation", pol)]
arrows = [(1.7, 2.4, 2.0, 2.4), (3.6, 2.4, 3.9, 2.4), (5.5, 2.4, 5.8, 2.4),
          (7.4, 2.6, 7.7, 3.5), (7.4, 2.4, 7.7, 2.25), (7.4, 2.2, 7.7, 1.0)]
boxes("fig_pipeline", items, arrows, size=(9, 3.4))

json.dump(S, open(os.path.join(RES, "summary.json"), "w"), indent=1)
print("ok", NS)
