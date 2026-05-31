#!/usr/bin/env python3
"""CITE-seq pipeline: predict surface CD45RA abundance from 1500-HVG
transcriptomes, then attribute + extract cytotoxic-state logic.

Expected (paper):
    * MLP Pearson r ~ 0.80 for CD45RA
    * IG prioritises cytotoxic machinery: GNLY, GZMB, KLRD1
    * DT resolves a mature cytotoxic state (KLRD1+/NKG7+/GZMB+/CST3-) and a
      primed pre-effector state (NKG7+/GZMB-/S100A12-)

Recipe (from the CITE preprocessing + seed11 checkpoint): 1500 HVG features
(already z-scored), 256-hidden MLP, 40000 epochs (lr 2e-4, wd 2e-3, seed 11).

Usage:  python run_cite.py [--device auto] [--epochs 40000]
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from pitch.pipeline import PipelineConfig, run_pipeline  # noqa: E402

DATA = os.path.join(REPO_ROOT, "data", "cite", "cite_cd45ra_1500hvg.parquet")
OUT = os.path.join(REPO_ROOT, "results", "cite")
TARGET = "CD45RA"


def load():
    """Load the distilled CITE matrix; return (HVG genes X, CD45RA y, gene names, target name)."""
    df = pd.read_parquet(DATA)
    feat_names = [c for c in df.columns if c != TARGET]
    X = df[feat_names].values
    y = df[TARGET].values
    return X, y, feat_names, TARGET


def main():
    """Run the CITE-seq CD45RA attribution pipeline."""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=40000)
    args = p.parse_args()

    cfg = PipelineConfig(
        name="cite",
        load_fn=load,
        out_dir=OUT,
        variance_select_top=None,
        zscore_features=False,         # 1500-HVG matrix is already z-scored
        hidden_size=256,
        dropout=0.5,
        epochs=args.epochs,
        lr=2e-4,
        weight_decay=2e-3,
        seed=11,
        device=args.device,
        expected={
            "mlp_pearson_r": "~0.80",
            "ig_top_features": "GNLY, GZMB, KLRD1",
            "dt_states": "mature (KLRD1+/NKG7+/GZMB+/CST3-), primed (NKG7+/GZMB-/S100A12-)",
        },
    )
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
