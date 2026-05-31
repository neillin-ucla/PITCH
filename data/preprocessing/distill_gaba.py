#!/usr/bin/env python3
"""Distil the GABA (Gouwens 2020 patch-seq) data into a portable npz.

The source ``gouwens2020.pickle`` (17 MB) is already the compact, pipeline-used
form: gene expression X (3395 x 1252), ephys features Y (3395 x 55, including
input resistance), and the name/colour metadata.  We re-save it as a versioned
``.npz`` (+ JSON sidecar for the dict metadata) so the repo ships no pickle
(safer to load) and drops the redundant 46 MB Excel copy.

Usage:
  python distill_gaba.py --pickle <path to gouwens2020.pickle>
"""
from __future__ import annotations

import argparse
import json
import os
import pickle

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "data", "gaba")
DEFAULT_PICKLE = os.path.abspath(os.path.join(REPO_ROOT, "..", "raw_scripts", "GABA",
                                              "gouwens2020.pickle"))


def main():
    """Convert the Gouwens patch-seq pickle into a portable npz under data/gaba/."""
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", default=DEFAULT_PICKLE)
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(args.pickle, "rb") as f:
        d = pickle.load(f)

    X = np.asarray(d["X"], dtype=np.float32)
    Y = np.asarray(d["Y"], dtype=np.float32)
    gene_names = np.asarray(d["gene_names"]).astype(str)
    ephys_features = np.asarray(d["ephys_features"]).astype(str)
    celltypes = np.asarray(d["celltypes"])

    np.savez_compressed(
        os.path.join(OUT_DIR, "gaba_gouwens2020.npz"),
        X=X, Y=Y, gene_names=gene_names,
        ephys_features=ephys_features, celltypes=celltypes,
    )
    # dict metadata (celltype map, colours) -> JSON sidecar
    meta = {
        "celltype_map": {str(k): v for k, v in dict(d.get("map", {})).items()},
        "colors": {str(k): (v.tolist() if hasattr(v, "tolist") else v)
                   for k, v in dict(d.get("colors", {})).items()},
    }
    with open(os.path.join(OUT_DIR, "gaba_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2, default=str)

    print(f"X={X.shape} genes={gene_names.shape[0]}  Y={Y.shape} ephys={ephys_features.shape[0]}")
    # confirm input-resistance target is present
    ir = [i for i, n in enumerate(ephys_features) if "input" in n.lower() and "resist" in n.lower()]
    print(f"input-resistance ephys index: {ir} -> {[ephys_features[i] for i in ir]}")
    total = sum(os.path.getsize(os.path.join(OUT_DIR, f)) for f in os.listdir(OUT_DIR))
    print(f"[distill_gaba] wrote {OUT_DIR}  ({total/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
