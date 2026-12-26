import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from fl_core import *

OUT = os.path.join(HERE, "..", "results")
ROUNDS = 40


def ev(S, m, rng):
    Mva, Mte = score_matrix(S, m, S.Xva), score_matrix(S, m, S.Xte)
    r = evaluate(S, Mva, Mte)
    e = explain_clients(S, m, rng)
    return {"eer": r["eer"], "far": r["far"], "frr": r["frr"],
            "ccec": e["ccec"], "fg": e["fidelity_gain"], "ecfs": e["ecfs"]}


def main(seeds):
    out = {"mu": {}, "local_epochs": {}, "clients": {}}
    for sd in seeds:
        rng = np.random.RandomState(sd)
        S = Setup(sd)
        for mu in [0.0, 0.01, 0.1, 1.0, 5.0]:
            m, _ = run_federated(S, ROUNDS, 2, mu=mu)
            out["mu"].setdefault(str(mu), []).append(ev(S, m, rng))
        for le in [1, 2, 5]:
            m, _ = run_federated(S, ROUNDS, le)
            out["local_epochs"].setdefault(str(le), []).append(ev(S, m, rng))
        print(sd, "mu/epochs done", flush=True)
        for K in [3, 5, 10]:
            SK = Setup(sd, k_clients=K)
            ent = {}
            ent["fedavg"] = ev(SK, run_federated(SK, ROUNDS, 2)[0], rng)
            ent["fedprox"] = ev(SK, run_federated(SK, ROUNDS, 2, mu=0.1)[0], rng)
            ent["local"] = ev(SK, run_local_only(SK, ROUNDS * 2), rng)
            for k, v in ent.items():
                out["clients"].setdefault(str(K), {}).setdefault(k, []).append(v)
        print(sd, "clients done", flush=True)
    json.dump(out, open(os.path.join(OUT, "ablation.json"), "w"))


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1].split(",")])
