"""Per-user (goat/sheep) error analysis on the saved test score matrices.

For every seed, method and claimed user, the EER is computed from that user's own genuine
test trials against all impostor trials claiming that user. Writes results/peruser.json and
figures/fig_peruser.png.
"""
import json, os, sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fl_core import eer_of

RES = os.path.join(HERE, "..", "results")
FIG = os.path.join(HERE, "..", "figures")
METHODS = ["centralised", "local", "fedavg", "fedprox"]
LABEL = {"centralised": "Centralised", "local": "Local-only", "fedavg": "FedAvg", "fedprox": "FedProx"}


def main():
    per = {m: [] for m in METHODS}
    for f in sorted(glob.glob(os.path.join(RES, "scores_seed*.npz"))):
        d = np.load(f)
        yte = d["yte"]
        for m in METHODS:
            M = d[m + "_test"]
            e = []
            for k in range(M.shape[1]):
                g = M[yte == k, k]
                i = M[yte != k, k]
                e.append(float(eer_of(g, i)[0]))
            per[m].append(e)
    out = {}
    for m in METHODS:
        a = np.array(per[m])
        flat = a.ravel()
        mean_u = a.mean(0)
        out[m] = dict(
            median=float(np.median(flat)), mean=float(flat.mean()), p90=float(np.percentile(flat, 90)),
            max=float(flat.max()), frac_zero=float((flat == 0).mean()),
            frac_gt_2x_mean=float((flat > 2 * flat.mean()).mean()),
            worst10_share=float(np.sort(flat)[-len(flat) // 10:].sum() / flat.sum()),
            per_user_mean=[float(x) for x in mean_u])
    a_f, a_c, a_l = (np.array(out[m]["per_user_mean"]) for m in ("fedavg", "centralised", "local"))
    from scipy.stats import spearmanr
    out["spearman_fedavg_central"] = float(spearmanr(a_f, a_c)[0])
    out["spearman_local_central"] = float(spearmanr(a_l, a_c)[0])
    out["spearman_fedavg_local"] = float(spearmanr(a_f, a_l)[0])
    out["n_users"] = int(len(a_f))
    json.dump(out, open(os.path.join(RES, "peruser.json"), "w"), indent=1)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    data = [np.array(per[m]).ravel() * 100 for m in METHODS]
    ax[0].boxplot(data, labels=[LABEL[m] for m in METHODS], showfliers=True)
    ax[0].set_ylabel("Per-user EER (%)")
    ax[0].set_title("Distribution over users and seeds")
    ax[1].scatter(a_c * 100, a_f * 100, s=18)
    lim = max(a_c.max(), a_f.max()) * 100 * 1.05
    ax[1].plot([0, lim], [0, lim], "k--", lw=0.8)
    ax[1].set_xlabel("Centralised per-user EER (%)")
    ax[1].set_ylabel("FedAvg per-user EER (%)")
    ax[1].set_title("Users are hard or easy for both")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig_peruser.png"), dpi=200)
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict)}))
    for m in METHODS:
        print(m, {k: round(v, 4) for k, v in out[m].items() if k != "per_user_mean"})


if __name__ == "__main__":
    main()
