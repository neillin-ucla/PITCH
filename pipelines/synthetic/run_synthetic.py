#!/usr/bin/env python3
"""Synthetic ground-truth validation of the PITCH pipeline.

Generates data from a known analytic target with linear, quadratic and
sigmoidal-interaction terms, trains an MLP to fit it, then runs Integrated
Gradients + a decision tree to recover the underlying logic.

Target function:
    f = 2*x0 - 3*x1**2 + 5*sigma(x2)*sigma(x1 + x3)

Expected results (paper):
    * MLP fit R^2 > 0.99
    * IG identifies x1 as the dominant (negative) regulator
    * DT on the lowest-10% (most negative) x1-attribution cells (n=16,000)
      recovers boundaries at the extremes of x1 (|x1| ~ 1.6-1.75) with x3
      interaction terms in the non-extreme regime.

Usage:
    python run_synthetic.py [--device auto] [--seed 1] [--epochs 100]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree
from torch.utils.data import DataLoader, TensorDataset

# Make the shared `pitch` package importable when run from anywhere.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from pitch.device import pick_device, set_seed, describe_device  # noqa: E402
from pitch.models import SyntheticMLP  # noqa: E402
from pitch.ig import compute_ig, ig_ranking  # noqa: E402
from pitch.tree import fit_tree, extract_rules, positive_leaf_summary  # noqa: E402
from pitch.metrics import regression_metrics  # noqa: E402

OUT_DIR = os.path.join(REPO_ROOT, "results", "synthetic")


def sigmoid(x):
    """Numerically-standard logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-x))


def synthetic_function(X):
    """Ground-truth target: 2*x0 - 3*x1**2 + 5*sigma(x2)*sigma(x1+x3)."""
    return (2 * X[:, 0] - 3 * X[:, 1] ** 2
            + 5 * sigmoid(X[:, 2]) * sigmoid(X[:, 1] + X[:, 3]))


def main():
    """Generate synthetic data, fit the MLP, then recover the logic via IG + a decision tree."""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--n_samples", type=int, default=20000)
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"[synthetic] device = {describe_device(device)}")

    d = 4
    X = np.random.randn(args.n_samples, d).astype("float32")
    y = (synthetic_function(X) + np.random.randn(args.n_samples) * 0.05).astype("float32")

    # ---- train (minibatch Adam, matching the original synthetic recipe) ----
    model = SyntheticMLP(input_dim=d, hidden_dim=args.hidden, output_dim=1).to(device)
    ds = TensorDataset(torch.tensor(X), torch.tensor(y).reshape(-1, 1))
    dl = DataLoader(ds, batch_size=64, shuffle=True)
    crit = nn.MSELoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    model.train()
    for epoch in range(args.epochs):
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        if (epoch + 1) % 20 == 0:
            print(f"  epoch {epoch + 1}/{args.epochs}  loss={loss.item():.4f}")

    # ---- evaluate on a fresh validation draw ----
    Xv = np.random.randn(2000, d).astype("float32")
    yv = synthetic_function(Xv).astype("float32")
    model.eval()
    with torch.no_grad():
        yp = model(torch.tensor(Xv).to(device)).cpu().numpy().squeeze()
    fit = regression_metrics(yv, yp)
    print(f"[synthetic] fit: r={fit['pearson_r']:.4f}  R2={fit['r2']:.4f}")

    # ---- Integrated Gradients on the full sample (consistent model) ----
    _, attr = compute_ig(model, X, device=device, n_steps=50)
    ranking = ig_ranking(attr, [f"x{i}" for i in range(d)])
    print(f"[synthetic] IG ranking (mean|attr|): {[(n, round(s, 3)) for n, s in ranking]}")
    dominant = ranking[0][0]
    dom_idx = int(dominant[1:])

    # ---- DT on the LOWEST 10% (most negative) attribution of the dominant
    #      feature == the strong-negative-regulator cells ----
    label_by = attr[:, dom_idx]
    thr = np.percentile(label_by, 10)
    labels = np.where(label_by < thr, 1, 0)

    Xtr, _, ytr, _ = train_test_split(X, labels, test_size=0.2, random_state=args.seed)
    print(f"[synthetic] DT trained on n={len(Xtr)} (target=lowest-10% {dominant} attribution)")
    clf = fit_tree(Xtr, ytr, max_depth=4, max_leaf_nodes=10,
                   min_samples_leaf=5, pos_class_weight=None)
    rules = extract_rules(clf, [f"x{i}" for i in range(d)])
    summary = positive_leaf_summary(rules)

    # Report the x1 boundaries used at the root splits.
    print("[synthetic] target-class (positive) leaf rules:")
    for r in rules:
        if r.predicted_class == 1:
            print(f"   - {' AND '.join(r.conditions)}  "
                  f"(precision={r.precision:.3f}, n={r.n_samples})")

    # ---- persist results ----
    report = {
        "device": describe_device(device),
        "seed": args.seed,
        "fit": fit,
        "ig_ranking": ranking,
        "dominant_feature": dominant,
        "dt_train_n": int(len(Xtr)),
        "dt_n_positive_leaves": summary["n_positive_leaves"],
        "dt_best_precision": summary["best_precision"],
        "dt_positive_rules": [
            {"conditions": r.conditions, "precision": r.precision, "n": r.n_samples}
            for r in rules if r.predicted_class == 1
        ],
        "expected": {"fit_r2": ">0.99", "dominant": "x1",
                     "x1_boundaries": "x1 > ~1.75 or x1 <= ~-1.6"},
    }
    with open(os.path.join(OUT_DIR, "synthetic_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # tree figure
    plt.figure(figsize=(24, 14))
    plot_tree(clf, filled=True, feature_names=[f"x{i}" for i in range(d)])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "synthetic_tree.pdf"))
    plt.close()

    print(f"[synthetic] wrote results to {OUT_DIR}")
    ok = (fit["r2"] > 0.99) and (dominant == "x1")
    print(f"[synthetic] REPRODUCED PAPER: {ok}")


if __name__ == "__main__":
    main()
