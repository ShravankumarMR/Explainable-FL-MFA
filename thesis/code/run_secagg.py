"""Secure-aggregation simulation (pairwise additive masking, Bonawitz-style)
with fixed-point encoding and single-dropout recovery; evaluated inside the
same FedAvg pipeline used for the main experiments."""
import json, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from fl_core import *

OUT = os.path.join(HERE, "..", "results")
SCALE, MOD = 2 ** 16, 2 ** 32


def mask_for(seed, rnd, i, j, n):
    rs = np.random.RandomState([seed, rnd, min(i, j), max(i, j)])
    return rs.randint(0, MOD, size=n, dtype=np.uint64)


def quantise(v):
    q = np.round(v.numpy().astype(np.float64) * SCALE).astype(np.int64)
    return (q % MOD).astype(np.uint64)


def client_message(vec, cid, K, seed, rnd):
    msg = quantise(vec)
    for j in range(K):
        if j == cid:
            continue
        m = mask_for(seed, rnd, cid, j, len(msg))
        msg = (msg + m) % MOD if cid < j else (msg + MOD - m) % MOD
    return msg


def server_sum(msgs, alive, K, seed, rnd):
    n = len(next(iter(msgs.values())))
    tot = np.zeros(n, dtype=np.uint64)
    for c in alive:
        tot = (tot + msgs[c]) % MOD
    dropped = [c for c in range(K) if c not in alive]
    for d in dropped:               # survivors reveal their pairwise seeds with d
        for c in alive:
            m = mask_for(seed, rnd, c, d, n)
            tot = (tot + MOD - m) % MOD if c < d else (tot + m) % MOD
    tot = tot.astype(np.int64)
    tot[tot >= MOD // 2] -= MOD
    return torch.tensor(tot.astype(np.float64) / SCALE, dtype=torch.float32)


def run_secure(S, rounds, local_epochs, drop_prob=0.0, lr=0.05, batch=64):
    gen = np.random.RandomState(S.seed + 5)
    gmodel = S.new_model(S.n_users)
    gvec = get_vec(gmodel)
    cdata = [S.client_data(c) for c in range(S.K)]
    sizes = np.array([len(d[1]) for d in cdata], dtype=np.float64)
    work = S.new_model(S.n_users)
    t_mask = t_server = 0.0
    max_err, corr = 0.0, []
    for r in range(rounds):
        deltas = []
        for c in range(S.K):
            set_vec(work, gvec)
            g2 = torch.Generator().manual_seed(S.seed * 7919 + r * 31 + c)
            train_local(work, cdata[c][0], cdata[c][1], local_epochs, lr, batch, g2)
            deltas.append(get_vec(work) - gvec)
        alive = [c for c in range(S.K) if gen.rand() >= drop_prob] or [0]
        w = sizes[alive] / sizes[alive].sum()
        weighted = {c: deltas[c] * float(wi) for c, wi in zip(alive, w)}
        t0 = time.time()
        msgs = {c: client_message(weighted[c], c, S.K, S.seed, r) for c in range(S.K)
                if c in alive}
        t_mask += time.time() - t0
        t0 = time.time()
        agg = server_sum(msgs, alive, S.K, S.seed, r)
        t_server += time.time() - t0
        plain = sum(weighted.values())
        max_err = max(max_err, float((agg - plain).abs().max()))
        if r == 0:
            c0 = alive[0]
            masked = msgs[c0].astype(np.int64)
            masked[masked >= MOD // 2] -= MOD
            corr.append(float(np.corrcoef(masked / SCALE, weighted[c0].numpy())[0, 1]))
        gvec = gvec + agg
    set_vec(gmodel, gvec)
    return gmodel, {"max_abs_error": max_err, "mask_time_s": t_mask,
                    "server_time_s": t_server, "masked_vs_plain_corr": corr[0]}


if __name__ == "__main__":
    res = {}
    for sd in [int(x) for x in sys.argv[1].split(",")]:
        S = Setup(sd)
        rng = np.random.RandomState(sd)
        entry = {}
        for name, dp in [("secagg", 0.0), ("secagg_dropout20", 0.2)]:
            m, st = run_secure(S, 40, 2, drop_prob=dp)
            r = evaluate(S, score_matrix(S, m, S.Xva), score_matrix(S, m, S.Xte))
            st.update({"eer": r["eer"], "far": r["far"], "frr": r["frr"]})
            entry[name] = st
            print(sd, name, st, flush=True)
        res[str(sd)] = entry
    json.dump(res, open(os.path.join(OUT, "secagg.json"), "w"))
