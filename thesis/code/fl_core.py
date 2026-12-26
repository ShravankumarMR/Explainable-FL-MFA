"""Core library for the dissertation experiments.

Federated learning of keystroke-dynamics authentication on the CMU
DSL-StrongPasswordData benchmark, with FedAvg, FedProx, clipped-and-noised
aggregation (differential privacy), explainability and consistency metrics.
CPU only; PyTorch + NumPy + scikit-learn.
"""
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "cmu.csv")
torch.set_num_threads(1)

FEATURES_PER_KEY = None  # filled by load_data


# ----------------------------------------------------------------- data
def load_data():
    df = pd.read_csv(DATA)
    feat_cols = list(df.columns[3:])
    users = sorted(df["subject"].unique())
    uid = {u: i for i, u in enumerate(users)}
    X = df[feat_cols].values.astype(np.float32)
    y = df["subject"].map(uid).values.astype(np.int64)
    sess = df["sessionIndex"].values
    split = np.where(sess <= 6, 0, np.where(sess == 7, 1, 2))  # train/val/test
    return X, y, split, feat_cols, len(users)


def partition_users(n_users, k_clients, seed):
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n_users)
    return [np.sort(a) for a in np.array_split(perm, k_clients)]


# ---------------------------------------------------------------- model
def make_model(d_in, n_out, hidden=(128, 64)):
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.ReLU()]
        d = h
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def get_vec(m):
    return torch.nn.utils.parameters_to_vector(m.parameters()).detach().clone()


def set_vec(m, v):
    torch.nn.utils.vector_to_parameters(v.clone(), m.parameters())


def train_local(model, X, y, epochs, lr, batch, gen, mu=0.0, ref=None):
    """Plain SGD; optional FedProx proximal term towards the vector ``ref``."""
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    lossf = nn.CrossEntropyLoss()
    n = X.shape[0]
    params = list(model.parameters())
    ref_list = None
    if mu > 0 and ref is not None:
        ref_list, off = [], 0
        for p in params:
            ref_list.append(ref[off:off + p.numel()].view_as(p))
            off += p.numel()
    model.train()
    for _ in range(epochs):
        idx = torch.randperm(n, generator=gen)
        for s in range(0, n, batch):
            b = idx[s:s + batch]
            opt.zero_grad()
            loss = lossf(model(X[b]), y[b])
            loss.backward()
            if ref_list is not None:
                for p, r in zip(params, ref_list):
                    p.grad.add_(mu * (p.data - r))
            opt.step()
    return model


@torch.no_grad()
def probs(model, X):
    model.eval()
    return torch.softmax(model(X), dim=1)


# --------------------------------------------------------- aggregation
def aggregate(global_vec, deltas, weights, clip=None, sigma=0.0, gen=None):
    """FedAvg when clip is None; otherwise clip each update to L2 norm ``clip``
    and add Gaussian noise N(0, (sigma*clip)^2) to the *sum* (central DP)."""
    K = len(deltas)
    if clip is None:
        w = torch.tensor(weights, dtype=torch.float32)
        w = w / w.sum()
        return global_vec + sum(wi * d for wi, d in zip(w, deltas))
    clipped = []
    for d in deltas:
        nrm = torch.linalg.norm(d)
        clipped.append(d * min(1.0, clip / (nrm.item() + 1e-12)))
    total = sum(clipped)
    if sigma > 0:
        total = total + torch.randn(total.shape, generator=gen) * sigma * clip
    return global_vec + total / K


def dp_epsilon(sigma, rounds, delta=1e-5):
    """Client-level (eps, delta) of `rounds` compositions of the Gaussian
    mechanism with sensitivity = clip, via Renyi DP (no subsampling)."""
    if sigma <= 0:
        return float("inf")
    best = float("inf")
    for a in np.concatenate([np.linspace(1.01, 10, 400), np.linspace(10, 2000, 800)]):
        eps = rounds * a / (2 * sigma ** 2) + math.log(1 / delta) / (a - 1)
        best = min(best, eps)
    return best


# ---------------------------------------------------------- experiments
class Setup:
    def __init__(self, seed, k_clients=5, hidden=(128, 64)):
        X, y, split, self.feat_cols, self.n_users = load_data()
        self.seed, self.K, self.hidden = seed, k_clients, hidden
        tr = split == 0
        self.mu_, self.sd_ = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xs = (X - self.mu_) / self.sd_
        self.Xtr, self.ytr = torch.tensor(Xs[tr]), torch.tensor(y[tr])
        self.Xva, self.yva = torch.tensor(Xs[split == 1]), torch.tensor(y[split == 1])
        self.Xte, self.yte = torch.tensor(Xs[split == 2]), torch.tensor(y[split == 2])
        self.groups = partition_users(self.n_users, k_clients, seed)
        self.client_of = np.zeros(self.n_users, dtype=int)
        for c, g in enumerate(self.groups):
            self.client_of[g] = c
        self.d_in = Xs.shape[1]

    def client_data(self, c):
        m = torch.tensor(np.isin(self.ytr.numpy(), self.groups[c]))
        return self.Xtr[m], self.ytr[m]

    def new_model(self, n_out, seed_off=0):
        torch.manual_seed(self.seed * 1000 + seed_off)
        return make_model(self.d_in, n_out, self.hidden)


def run_centralised(S, epochs, lr=0.05, batch=64):
    gen = torch.Generator().manual_seed(S.seed)
    m = S.new_model(S.n_users)
    train_local(m, S.Xtr, S.ytr, epochs, lr, batch, gen)
    return m


def run_local_only(S, epochs, lr=0.05, batch=64):
    models = []
    for c, g in enumerate(S.groups):
        Xc, yc = S.client_data(c)
        remap = {int(u): i for i, u in enumerate(g)}
        yl = torch.tensor([remap[int(v)] for v in yc])
        gen = torch.Generator().manual_seed(S.seed * 100 + c)
        m = S.new_model(len(g), seed_off=7)
        train_local(m, Xc, yl, epochs, lr, batch, gen)
        models.append(m)
    return models


def run_federated(S, rounds, local_epochs, lr=0.05, batch=64, mu=0.0, clip=None,
                  sigma=0.0, log_acc=False):
    gen = torch.Generator().manual_seed(S.seed + 17)
    gmodel = S.new_model(S.n_users)          # identical server-created init
    gvec = get_vec(gmodel)
    cdata = [S.client_data(c) for c in range(S.K)]
    sizes = [len(d[1]) for d in cdata]
    work = S.new_model(S.n_users)
    curve = []
    for r in range(rounds):
        deltas = []
        for c in range(S.K):
            set_vec(work, gvec)
            g2 = torch.Generator().manual_seed(S.seed * 7919 + r * 31 + c)
            train_local(work, cdata[c][0], cdata[c][1], local_epochs, lr, batch, g2,
                        mu=mu, ref=gvec)
            deltas.append(get_vec(work) - gvec)
        gvec = aggregate(gvec, deltas, sizes, clip=clip, sigma=sigma, gen=gen)
        if log_acc:
            set_vec(gmodel, gvec)
            acc = (probs(gmodel, S.Xte).argmax(1) == S.yte).float().mean().item()
            curve.append(acc)
    set_vec(gmodel, gvec)
    return gmodel, curve


def score_matrix(S, model_or_list, X):
    """N x n_users matrix; entry [i,k] = model-assigned probability that sample i
    belongs to claimed user k (using user k's own client model for local-only)."""
    if isinstance(model_or_list, list):
        out = np.zeros((X.shape[0], S.n_users), dtype=np.float32)
        for c, g in enumerate(S.groups):
            P = probs(model_or_list[c], X).numpy()
            out[:, g] = P
        return out
    return probs(model_or_list, X).numpy()


def eer_of(gen_scores, imp_scores):
    y = np.r_[np.ones(len(gen_scores)), np.zeros(len(imp_scores))]
    s = np.r_[gen_scores, imp_scores]
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def trials(S, M, y, claims):
    g, im = [], []
    for k in claims:
        m = (y == k)
        g.append(M[m, k])
        im.append(M[~m, k])
    return np.concatenate(g), np.concatenate(im)


def evaluate(S, Mva, Mte):
    """Authentication metrics per client (pooled over its users' claims),
    averaged over clients. Thresholds fixed on validation (val-EER) and applied
    to the test sessions."""
    yv, yt = S.yva.numpy(), S.yte.numpy()
    eers, fars, frrs = [], [], []
    for g in S.groups:
        gv, iv = trials(S, Mva, yv, g)
        _, thr = eer_of(gv, iv)
        gt, it = trials(S, Mte, yt, g)
        eers.append(eer_of(gt, it)[0])
        fars.append(float((it >= thr).mean()))
        frrs.append(float((gt < thr).mean()))
    allg, allv = np.arange(S.n_users), None
    gt, it = trials(S, Mte, yt, allg)
    return {
        "eer": float(np.mean(eers)), "far": float(np.mean(fars)),
        "frr": float(np.mean(frrs)), "eer_pooled": eer_of(gt, it)[0],
        "eer_per_client": eers,
        "acc_id": float((Mte.argmax(1) == yt).mean()) if Mte.shape[1] == S.n_users else None,
    }


# ------------------------------------------------------- explainability
def integrated_gradients(model, X, target, steps=32):
    model.eval()
    total = torch.zeros_like(X)
    for a in (torch.arange(steps, dtype=torch.float32) + 0.5) / steps:
        xa = (a * X).clone().requires_grad_(True)
        out = model(xa)
        sel = out[torch.arange(len(X)), target].sum()
        g, = torch.autograd.grad(sel, xa)
        total += g
    return X * total / steps


def explain_clients(S, model_or_list, rng, topk=5):
    """Per-client IG importance vectors + fidelity (deletion) statistics."""
    yt = S.yte.numpy()
    vecs, d_top, d_rand, compl = [], [], [], []
    for c, g in enumerate(S.groups):
        m = np.isin(yt, g)
        X = S.Xte[m]
        if isinstance(model_or_list, list):
            model = model_or_list[c]
            remap = {int(u): i for i, u in enumerate(g)}
            tgt = torch.tensor([remap[int(v)] for v in yt[m]])
        else:
            model, tgt = model_or_list, torch.tensor(yt[m])
        A = integrated_gradients(model, X, tgt)
        vecs.append(A.abs().mean(0).numpy())
        with torch.no_grad():
            model.eval()
            p0 = torch.softmax(model(X), 1)[torch.arange(len(X)), tgt]
            lg1 = model(X)[torch.arange(len(X)), tgt]
            lg0 = model(torch.zeros_like(X))[torch.arange(len(X)), tgt]
            compl.append(float(((A.sum(1) - (lg1 - lg0)).abs() /
                                (lg1 - lg0).abs().clamp_min(1e-6)).median()))
            top = A.topk(topk, dim=1).indices
            Xm = X.clone()
            Xm.scatter_(1, top, 0.0)
            p1 = torch.softmax(model(Xm), 1)[torch.arange(len(X)), tgt]
            d_top.append(float((p0 - p1).mean()))
            dr = []
            for _ in range(5):
                ridx = torch.tensor(np.stack([rng.choice(X.shape[1], topk, replace=False)
                                              for _ in range(len(X))]))
                Xr = X.clone()
                Xr.scatter_(1, ridx, 0.0)
                pr = torch.softmax(model(Xr), 1)[torch.arange(len(X)), tgt]
                dr.append(float((p0 - pr).mean()))
            d_rand.append(float(np.mean(dr)))
    vecs = np.array(vecs)
    vecs_n = vecs / vecs.sum(1, keepdims=True)
    pair = [spearmanr(vecs_n[i], vecs_n[j])[0]
            for i in range(len(vecs)) for j in range(i + 1, len(vecs))]
    ccec = float(np.mean(pair))
    dt, dr_ = float(np.mean(d_top)), float(np.mean(d_rand))
    fg = (dt - dr_) / max(dt, 1e-6)
    ecfs = 0.0 if min(ccec, fg) <= 0 else 2 * ccec * fg / (ccec + fg)
    return {"ccec": ccec, "delta_top": dt, "delta_rand": dr_, "fidelity_gain": float(fg),
            "ecfs": float(ecfs), "ig_completeness_err": float(np.mean(compl)),
            "client_importance": vecs_n.tolist(),
            "global_importance": vecs_n.mean(0).tolist()}
