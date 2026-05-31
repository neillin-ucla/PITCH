"""Build per-(concentration, response) caches for the regression benchmark
from the distilled EGF data (no 7.6 GB Data_1.mat required).

Drop-in replacement for the original prepare_data.py: it exposes the same
public interface (CONCENTRATION, DATANUM, load_raw, extract, save, cache_path)
used by benchmark_models.py and benchmark_multi_response.py, but reads the
compact arrays in ../data/egf/ instead of the raw MATLAB file.

Usage:
    python prepare_data.py --conc_code 3 --all_responses   # cache 12 markers @10ng/mL
    python prepare_data.py --conc_code 3 --response 3       # just pERK
"""
from __future__ import annotations

import argparse
import os

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EGF_DIR = os.path.join(REPO_ROOT, "data", "egf")
CACHE_DIR = "cache"

CONCENTRATION = [0, 1, 6.25, 10, 25, 100]
DATANUM = [[13, 14, 15], [16, 17, 18], [10, 19, 20],
           [7, 8, 9], [4, 5, 6], [1, 2, 3]]

# response_idx (1-based, original LogResponseData column) -> column in the
# distilled responses matrix; populated by load_raw().
_RESP_COL: dict[int, int] = {}


def load_raw():
    """Return (egf_idx, responses, features) from the distilled EGF data."""
    features = np.load(os.path.join(EGF_DIR, "egf_features_z510.npy"))
    meta = np.load(os.path.join(EGF_DIR, "egf_meta.npz"), allow_pickle=True)
    egf_idx = meta["egf_idx"].astype(np.int64)
    responses = meta["responses"]
    global _RESP_COL
    _RESP_COL = {int(r): i for i, r in enumerate(meta["response_idx"])}
    return egf_idx, responses, features


def extract(conc_code, response_idx, egf_idx, responses, features):
    """Pull (X, Y, wells) for one concentration + response from distilled data."""
    if response_idx not in _RESP_COL:
        raise KeyError(
            f"response_idx {response_idx} not in distilled markers "
            f"{sorted(_RESP_COL)}. The 12 Fig-2C markers are distilled; "
            f"re-run data/preprocessing/distill_egf.py to add others.")
    mask = np.where(egf_idx == conc_code)[0]
    X = features[mask, :].astype(np.float32)
    Y = responses[mask, _RESP_COL[response_idx]].astype(np.float32)
    return X, Y, DATANUM[conc_code]


def cache_path(conc_code, response_idx):
    """Return the cache .npz path for a (concentration, response) pair."""
    return os.path.join(CACHE_DIR, f"conc{conc_code}_resp{response_idx}.npz")


def save(conc_code, response_idx, X, Y, wells):
    """Save an extracted (X, Y) split to the cache as a compressed .npz."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = cache_path(conc_code, response_idx)
    np.savez(path, X=X, Y=Y, conc_code=conc_code,
             concentration=CONCENTRATION[conc_code],
             response_idx=response_idx, wells=np.array(wells))
    print(f"  saved {path}   X={X.shape}  Y={Y.shape}")


def main():
    """Build per-(concentration, response) caches from the distilled EGF data."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--conc_code", type=int, default=3)
    ap.add_argument("--response", type=int, default=3)
    ap.add_argument("--all_responses", action="store_true")
    args = ap.parse_args()

    egf_idx, responses, features = load_raw()
    print(f"Loaded features={features.shape}, responses={responses.shape}")
    targets = sorted(_RESP_COL) if args.all_responses else [args.response]
    for r in targets:
        X, Y, wells = extract(args.conc_code, r, egf_idx, responses, features)
        save(args.conc_code, r, X, Y, wells)


if __name__ == "__main__":
    main()
