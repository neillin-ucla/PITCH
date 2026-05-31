#!/usr/bin/env python3
"""CosMx spatial-transcriptomics pipeline: predict Ki-67 protein abundance from
500 selected genes in cancer cells, then attribute + extract the mitotic-niche
logic.

Expected (paper):
    * MLP Pearson r ~ 0.59 (vs linear ~ 0.44)
    * IG top predictor = PTMA
    * DT delineates a mitotic subpopulation: RPLP0+/HNRNPA2B1+/TUBB4B+ (n~981)
    * dropout robustness: MLP holds r ~ 0.44 even with 70% of features removed

Recipe: 30,000 cancer cells x 500 genes (already z-scored), Ki-67 log1p target,
512-hidden MLP, 2000 epochs (lr 2e-4, wd 1e-4, seed 20).

Usage:
    python run_cosmx.py                 # main MLP+IG+DT pipeline
    python run_cosmx.py --dropout-sim   # feature-dropout robustness experiment
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from pitch.pipeline import PipelineConfig, run_pipeline  # noqa: E402
from pitch.device import pick_device, set_seed, describe_device  # noqa: E402
from pitch.models import MLPRegression  # noqa: E402
from pitch.train import train_mlp, predict  # noqa: E402
from pitch.metrics import regression_metrics  # noqa: E402
from sklearn.linear_model import LinearRegression as SKLinear  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

DATA = os.path.join(REPO_ROOT, "data", "cosmx", "cosmx_ki67_500genes.parquet")
OUT = os.path.join(REPO_ROOT, "results", "cosmx")
TARGET = "Ki-67"
SEED = 20


def load():
    """Load the distilled CosMx matrix; return (genes X, Ki-67 y, gene names, target name)."""
    df = pd.read_parquet(DATA)
    feat_names = [c for c in df.columns if c != TARGET]
    X = df[feat_names].values
    y = df[TARGET].values
    return X, y, feat_names, TARGET


def dropout_simulation(epochs, device_pref, fractions=(0.0, 0.3, 0.5, 0.7, 0.9)):
    """Retrain the MLP with a fraction of features randomly removed, recording
    test Pearson r at each level (paper: r ~ 0.44 still holds at 70% loss)."""
    os.makedirs(OUT, exist_ok=True)
    set_seed(SEED)
    device = pick_device(device_pref)
    print(f"[cosmx-dropout] device = {describe_device(device)}")
    X, y, feat_names, _ = load()
    X = X.astype(np.float32)
    y = y.astype(np.float32)
    rng = np.random.RandomState(SEED)

    rows = []
    for frac in fractions:
        n_keep = max(1, int(round(X.shape[1] * (1 - frac))))
        keep = np.sort(rng.choice(X.shape[1], n_keep, replace=False))
        Xs = X[:, keep]
        Xtr, Xte, ytr, yte = train_test_split(Xs, y, test_size=0.2, random_state=SEED)
        mlp = MLPRegression(Xs.shape[1], 512, 0.5)
        mlp = train_mlp(mlp, Xtr, ytr, device=device, n_epochs=epochs,
                        lr=2e-4, weight_decay=1e-4, log_every=epochs, verbose=False)
        mlp_r = regression_metrics(yte, predict(mlp, Xte, device))["pearson_r"]
        lin_r = regression_metrics(yte, SKLinear().fit(Xtr, ytr).predict(Xte))["pearson_r"]
        rows.append({"dropout_fraction": frac, "n_features": n_keep,
                     "mlp_pearson_r": mlp_r, "linear_pearson_r": lin_r})
        print(f"  dropout {frac:.0%}: {n_keep:3d} feats  MLP r={mlp_r:.3f}  linear r={lin_r:.3f}")

    with open(os.path.join(OUT, "cosmx_dropout_robustness.json"), "w") as f:
        json.dump({"expected": "MLP holds r~0.44 at 70% feature loss", "results": rows},
                  f, indent=2)
    print(f"[cosmx-dropout] wrote {OUT}/cosmx_dropout_robustness.json")


def main():
    """Run the CosMx Ki-67 pipeline (or the feature-dropout experiment with --dropout-sim)."""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=2000)
    p.add_argument("--dropout-sim", action="store_true",
                   help="run the feature-dropout robustness experiment instead")
    args = p.parse_args()

    if args.dropout_sim:
        dropout_simulation(args.epochs, args.device)
        return

    cfg = PipelineConfig(
        name="cosmx",
        load_fn=load,
        out_dir=OUT,
        variance_select_top=None,
        zscore_features=False,        # 500-gene matrix is already z-scored
        hidden_size=512,
        dropout=0.5,
        epochs=args.epochs,
        lr=2e-4,
        weight_decay=1e-4,
        seed=SEED,
        focus_feature="PTMA",         # paper: PTMA is the top IG predictor
        device=args.device,
        expected={
            "mlp_pearson_r": "~0.59 (vs linear ~0.44)",
            "ig_top_feature": "PTMA",
            "dt_rule": "RPLP0+/HNRNPA2B1+/TUBB4B+ (n~981)",
        },
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
