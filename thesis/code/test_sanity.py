"""Sanity checks for the thesis pipeline. Run: python test_sanity.py"""
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from fl_core import *
import run_secagg as sa


def test_identical_updates():
    g = torch.randn(100)
    d = torch.randn(100)
    out = aggregate(g, [d.clone() for _ in range(4)], [10, 20, 30, 40])
    assert torch.allclose(out, g + d, atol=1e-6)


def test_trial_counts():
    S = Setup(0)
    M = np.zeros((len(S.yte), S.n_users), dtype=np.float32)
    g, im = trials(S, M, S.yte.numpy(), np.arange(S.n_users))
    assert len(g) == 2550 and len(im) == 127500


def test_epsilon_monotone():
    e = [dp_epsilon(s, 40) for s in (0.1, 0.3, 1.0, 3.0)]
    assert all(a > b for a, b in zip(e, e[1:]))


def test_secagg_exact_with_dropout():
    K, n = 5, 500
    vs = [torch.randn(n) * 0.1 for _ in range(K)]
    alive = [0, 1, 3, 4]
    msgs = {c: sa.client_message(vs[c], c, K, 3, 0) for c in alive}
    agg = sa.server_sum(msgs, alive, K, 3, 0)
    plain = sum(vs[c] for c in alive)
    assert (agg - plain).abs().max() < 1e-4


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
