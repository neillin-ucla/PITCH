#!/usr/bin/env python3
"""Distil the 7.6 GB EGF ``Data_1.mat`` into the compact arrays the pipeline
actually uses, so the raw MATLAB file can be dropped from the repo.

What the EGF pipeline consumes:
  * z-scored 510-feature single-cell matrix  (already in FeatureData-z-510.npy,
    145,024 valid-well cells x 510 features) -> stored as float32
  * the EGF concentration label per cell      (derived from LinearIndex)
  * the 12 signalling-marker response values   (rows of LogResponseData)
  * feature names (510) and response names (12)

Everything else in the .mat (raw 1300-feature matrix, colormaps, UMAP coords,
per-image #refs# data -> ~7 GB) is unused and discarded.

Output (~300 MB, vs 8.2 GB raw):
  data/egf/egf_features_z510.npy   float32 (145024, 510)
  data/egf/egf_meta.npz            egf_idx, linear_index, responses (12 cols),
                                   response_names, concentrations, wells
  data/egf/feature_names.txt       510 names

Usage:
  python distill_egf.py --mat <path to Data_1.mat> --npy <FeatureData-z-510.npy>
"""
from __future__ import annotations

import argparse
import os

import h5py
import numpy as np

CONCENTRATION = [0, 1, 6.25, 10, 25, 100]
DATANUM = [[13, 14, 15], [16, 17, 18], [10, 19, 20],
           [7, 8, 9], [4, 5, 6], [1, 2, 3]]
ALL_WELLS = [w for grp in DATANUM for w in grp]
# (1-based response_idx, name) — the 12 signaling markers used in the benchmark.
RESPONSES = [(123, 'pRSK'), (153, 'pGSK3B'), (3, 'pERK'), (33, 'pAKT'),
             (78, 'pS6'), (183, 'pPI3K'), (168, 'pMEK'), (93, 'FoxO1'),
             (108, 'pMTOR'), (18, 'pEGFR'), (48, 'pFAK'), (63, 'FoxO3a')]

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "data", "egf")
SRC = os.path.abspath(os.path.join(REPO_ROOT, "..", "Model_Benchmarking"))


def well_to_conc_idx(linear_index):
    """Map each cell's well id to its EGF concentration index (0..5)."""
    egf_idx = np.full(linear_index.shape, -1, dtype=np.int8)
    for ci, wells in enumerate(DATANUM):
        egf_idx[np.isin(linear_index, wells)] = ci
    return egf_idx


def main():
    """Extract the compact EGF arrays the pipeline uses (features + 12 responses + labels) into data/egf/."""
    p = argparse.ArgumentParser()
    p.add_argument("--mat", default=os.path.join(SRC, "Data_1.mat"))
    p.add_argument("--npy", default=os.path.join(SRC, "FeatureData-z-510.npy"))
    p.add_argument("--feature_names", default=os.path.join(SRC, "feature_name.txt"))
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    # --- features (already valid-well subset); downcast float64 -> float32 ---
    feats = np.load(args.npy).astype(np.float32)
    print(f"features: {feats.shape} {feats.dtype}  ({feats.nbytes/1e6:.0f} MB)")

    # --- small arrays pulled lazily from the HDF5 (never the full raw matrix) ---
    with h5py.File(args.mat, "r") as mat:
        linear_index = np.array(mat["LinearIndex"]).T.squeeze()
        keep = np.where(np.isin(linear_index, ALL_WELLS))[0]
        linear_index = linear_index[keep].astype(np.int16)
        # read only the 12 needed response rows, then subset to valid-well cells
        lrd = mat["LogResponseData"]  # shape (227, 242296)
        rows = np.array([idx - 1 for idx, _ in RESPONSES])
        resp = lrd[np.sort(rows), :]            # (12, 242296) — slice rows
        order = np.argsort(np.argsort(rows))    # restore RESPONSES order
        resp = resp[order][:, keep].T.astype(np.float32)  # (n_cells, 12)

    assert feats.shape[0] == linear_index.shape[0], \
        f"feature rows {feats.shape[0]} != linear_index {linear_index.shape[0]}"

    egf_idx = well_to_conc_idx(linear_index)
    resp_names = [name for _, name in RESPONSES]

    np.save(os.path.join(OUT_DIR, "egf_features_z510.npy"), feats)
    np.savez_compressed(
        os.path.join(OUT_DIR, "egf_meta.npz"),
        egf_idx=egf_idx,
        linear_index=linear_index,
        responses=resp,
        response_names=np.array(resp_names),
        response_idx=np.array([i for i, _ in RESPONSES]),
        concentrations=np.array(CONCENTRATION),
        wells=np.array(ALL_WELLS),
    )

    # feature names
    if os.path.exists(args.feature_names):
        with open(args.feature_names) as f:
            names = [ln.strip() for ln in f]
        with open(os.path.join(OUT_DIR, "feature_names.txt"), "w") as f:
            f.write("\n".join(names))
        print(f"feature names: {len(names)}")

    # report
    for ci, c in enumerate(CONCENTRATION):
        print(f"  conc {c:>6} ng/mL : {(egf_idx == ci).sum():>7d} cells")
    print(f"responses: {resp.shape}  markers={resp_names}")
    total = sum(os.path.getsize(os.path.join(OUT_DIR, f))
                for f in os.listdir(OUT_DIR))
    print(f"[distill_egf] wrote {OUT_DIR}  ({total/1e6:.0f} MB total)")


if __name__ == "__main__":
    main()
