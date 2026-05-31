#!/usr/bin/env python3
"""GABA patch-seq pipeline: predict neuronal input resistance
(Rin) from single-cell gene expression, then attribute + extract logic.

Expected (paper):
    * MLP Pearson r ~ 0.77 for Rin
    * IG top feature = Fxyd6 (also Kcnq5, Kcnmb4, Htr3a)
    * DT recovers CGE-VIP (Htr3a+/Cnr1+) and MGE-SST (Kcnq5-/Pde1a+/Coro6+)
      interneuron subclasses

Recipe (from raw_scripts/GABA/convert_data.py + simpletrain.py): select the
top-1000 highest-variance genes from the 1252 in the source, z-score, train a
512-hidden MLP for 2000 epochs (lr 2e-4, wd 1e-3, seed 11).

Usage:  python run_gaba.py [--device auto] [--epochs 2000]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from pitch.pipeline import PipelineConfig, run_pipeline  # noqa: E402

DATA = os.path.join(REPO_ROOT, "data", "gaba", "gaba_gouwens2020.npz")
OUT = os.path.join(REPO_ROOT, "results", "gaba")
TARGET = "input resistance"


def load():
    """Load distilled GABA data; return (gene matrix X, input-resistance y, gene names, target name)."""
    d = np.load(DATA, allow_pickle=True)
    X = d["X"]                                   # (3395, 1252) gene expression
    Y = d["Y"]                                   # (3395, 55) ephys features
    ephys = [str(e) for e in d["ephys_features"]]
    gene_names = [str(g) for g in d["gene_names"]]
    y = Y[:, ephys.index(TARGET)]
    return X, y, gene_names, TARGET


def main():
    """Run the GABA input-resistance (Rin) attribution pipeline."""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=2000)
    args = p.parse_args()

    cfg = PipelineConfig(
        name="gaba",
        load_fn=load,
        out_dir=OUT,
        variance_select_top=1000,
        zscore_features=True,
        hidden_size=512,
        dropout=0.5,
        epochs=args.epochs,
        lr=2e-4,
        weight_decay=1e-3,
        seed=11,
        device=args.device,
        expected={
            "mlp_pearson_r": "~0.77",
            "ig_top_feature": "Fxyd6 (also Kcnq5, Kcnmb4, Htr3a)",
            "dt_subclasses": "CGE-VIP (Htr3a+/Cnr1+), MGE-SST (Kcnq5-/Pde1a+/Coro6+)",
        },
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
