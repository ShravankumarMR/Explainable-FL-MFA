import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from fl_core import *

OUT = os.path.join(HERE, "..", "results")
os.makedirs(OUT, exist_ok=True)
ROUNDS, LE = 40, 2


def eval_model(S, m, rng, explain=True):
    Mva, Mte = score_matrix(S, m, S.Xva), score_matrix(S, m, S.Xte)
    r = evaluate(S, Mva, Mte)
    if explain:
        r["explain"] = explain_clients(S, m, rng)
    return r, Mva, Mte


def run_seed(seed, dp_sigmas, clip):
    S = Setup(seed)
    rng = np.random.RandomState(seed)
    res, store = {}, {}
    t = time.time()
    m = run_centralised(S, ROUNDS * LE)
    res["centralised"], a, b = eval_model(S, m, rng); store["centralised"] = (a, b)
    print(seed, "central", res["centralised"]["eer"], time.time() - t, flush=True)
    ms = run_local_only(S, ROUNDS * LE)
    res["local"], a, b = eval_model(S, ms, rng); store["local"] = (a, b)
    print(seed, "local", res["local"]["eer"], flush=True)
    m, curve = run_federated(S, ROUNDS, LE, log_acc=True)
    res["fedavg"], a, b = eval_model(S, m, rng); store["fedavg"] = (a, b)
    res["fedavg"]["curve"] = curve
    print(seed, "fedavg", res["fedavg"]["eer"], flush=True)
    m, curve = run_federated(S, ROUNDS, LE, mu=0.1, log_acc=True)
    res["fedprox"], a, b = eval_model(S, m, rng); store["fedprox"] = (a, b)
    res["fedprox"]["curve"] = curve
    print(seed, "fedprox", res["fedprox"]["eer"], flush=True)
    for s in dp_sigmas:
        m, curve = run_federated(S, ROUNDS, LE, clip=clip, sigma=s, log_acc=True)
        k = f"dp_sigma_{s}"
        res[k], a, b = eval_model(S, m, rng); store[k] = (a, b)
        res[k]["curve"] = curve
        res[k]["epsilon"] = dp_epsilon(s, ROUNDS)
        print(seed, k, res[k]["eer"], res[k]["epsilon"], flush=True)
    np.savez_compressed(os.path.join(OUT, f"scores_seed{seed}.npz"),
                        yva=S.yva.numpy(), yte=S.yte.numpy(),
                        **{f"{k}_{n}": v[i] for k, v in store.items()
                           for i, n in enumerate(["val", "test"])})
    return res


if __name__ == "__main__":
    seeds = [int(x) for x in sys.argv[1].split(",")]
    sig = [float(x) for x in sys.argv[2].split(",")]
    clip = float(sys.argv[3])
    for sd in seeds:
        r = run_seed(sd, sig, clip)
        json.dump(r, open(os.path.join(OUT, f"main_seed{sd}.json"), "w"))
