#!/usr/bin/env python3
"""Fit the rupture-risk head on its SYNTHETIC label rule.

There are no rupture outcome labels in this project's data, so this trains on
the documented rule in afpipe/risk.py (size, aspect ratio, detection score,
low-WSS fraction up; mean WSS down). It exists so the third stage is a real
trained network with real weights, and so the feature contract is exercised.
It does not make the output clinical.

    python3 train_risk.py --out weights/risk_head.pt
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from afpipe.risk import FEATURES, SYNTHETIC_RULE, _mlp, synthetic_label  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="weights/risk_head.pt")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    X = np.stack([
        rng.uniform(0.05, 0.99, a.n),     # detect_score
        rng.uniform(2.0, 8.0, a.n),       # region radius mm
        rng.uniform(1.0, 2.5, a.n),       # aspect ratio
        rng.uniform(0.1, 40.0, a.n),      # mean WSS Pa
        rng.uniform(0.0, 1.0, a.n),       # low-WSS fraction
        rng.uniform(0.05, 0.6, a.n),      # velocity rel L2
        rng.uniform(2.0, 25.0, a.n),      # size mm
        rng.uniform(30.0, 85.0, a.n),     # age
    ], 1)
    y = np.array([synthetic_label(x) for x in X])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = torch.tensor(((X - mu) / sd).astype(np.float32))
    Y = torch.tensor(y[:, None].astype(np.float32))
    torch.manual_seed(a.seed)
    net = _mlp()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for e in range(a.epochs):
        loss = ((net(Z) - Y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (e + 1) % 100 == 0:
            print(f"epoch {e + 1} mse {loss.item():.6f}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    torch.save({"model": net.state_dict(), "mean": mu, "std": sd,
                "features": FEATURES, "label_rule": SYNTHETIC_RULE}, a.out)
    with torch.no_grad():
        p = torch.sigmoid(net(Z)).numpy()[:, 0]
    print(json.dumps({"weights": a.out, "n": a.n,
                      "corr_with_rule": float(np.corrcoef(p, y)[0, 1]),
                      "label_rule": SYNTHETIC_RULE}, indent=1))


if __name__ == "__main__":
    main()
