#!/usr/bin/env python3
"""Distil the preprocessed CosMx and CITE feature tables (large .xlsx) into
compact, fast-loading parquet.

Both datasets ship a single preprocessed matrix where every column is a feature
and the last column is the prediction target:
  * CosMx: 30,000 cancer cells x 500 genes + ``Ki-67``     (166 MB xlsx)
  * CITE : 8,617 cells x 1500 HVG genes + ``CD45RA``        (174 MB xlsx)

These are already the pipeline-used form (downsampled, feature-selected,
z-scored where applicable).  We convert xlsx -> parquet (float32), which is
~5-8x smaller and loads in well under a second instead of minutes, and lets the
repo drop the Excel copies and the raw h5ad/CSV sources.

Usage:
  python distill_tabular.py --which cosmx
  python distill_tabular.py --which cite
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_ROOT = os.path.abspath(os.path.join(REPO_ROOT, ".."))

CONFIG = {
    "cosmx": {
        "xlsx": os.path.join(SRC_ROOT, "data", "CosMx",
                             "cancer_cells_Ki67_dualgaters_cleaned_500_0409.xlsx"),
        "out_dir": os.path.join(REPO_ROOT, "data", "cosmx"),
        "out_name": "cosmx_ki67_500genes.parquet",
        "target": "Ki-67",
    },
    "cite": {
        "xlsx": os.path.join(SRC_ROOT, "data", "CITE",
                             "CITEseq_1500HVG_CD45RA_naive.xlsx"),
        "out_dir": os.path.join(REPO_ROOT, "data", "cite"),
        "out_name": "cite_cd45ra_1500hvg.parquet",
        "target": "CD45RA",
    },
}


def main():
    """Convert a preprocessed CosMx/CITE Excel sheet into compact float32 parquet."""
    p = argparse.ArgumentParser()
    p.add_argument("--which", required=True, choices=list(CONFIG))
    args = p.parse_args()
    cfg = CONFIG[args.which]

    os.makedirs(cfg["out_dir"], exist_ok=True)
    print(f"[{args.which}] reading {cfg['xlsx']} (this can take a minute) ...")
    df = pd.read_excel(cfg["xlsx"], engine="openpyxl")
    print(f"[{args.which}] shape={df.shape}  target col present: "
          f"{cfg['target'] in df.columns} (last col = {df.columns[-1]!r})")

    # downcast numeric columns to float32 to halve size
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].astype(np.float32)

    out = os.path.join(cfg["out_dir"], cfg["out_name"])
    df.to_parquet(out, index=False)
    size = os.path.getsize(out)
    print(f"[{args.which}] wrote {out}  ({size/1e6:.1f} MB, was "
          f"{os.path.getsize(cfg['xlsx'])/1e6:.0f} MB xlsx)")


if __name__ == "__main__":
    main()
