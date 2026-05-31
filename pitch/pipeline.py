"""Unified PITCH attribution pipeline for single-target tabular datasets.

The GABA, CosMx and CITE analyses share one recipe:

    load (features X, target y)
      -> [optional] select top-N highest-variance features
      -> [optional] z-score features
      -> train/test split, train MLPRegression on device (CPU/MPS/CUDA)
      -> evaluate (Pearson r / R^2 / RMSE) vs a linear baseline
      -> Integrated Gradients -> rank features by mean |attribution|
      -> pick a focus feature (default: top-ranked), label the top-10% IG cells
         as the positive class, self-exclude the focus feature, fit a CART
         decision tree, and extract the leaf rules + precision.

EGF uses a condition-specific variant (see pipelines/egf) and is not handled
here.  Keeping this single implementation is what removes the per-dataset
copy-paste of the original scripts.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
from sklearn.linear_model import LinearRegression as SKLinear
from sklearn.metrics import precision_score
from sklearn.model_selection import train_test_split

from .device import pick_device, set_seed, describe_device
from .models import MLPRegression
from .train import train_mlp, predict
from .ig import compute_ig, ig_ranking
from .tree import label_from_ig, fit_tree, extract_rules, positive_leaf_summary
from .metrics import regression_metrics


@dataclass
class PipelineConfig:
    """Configuration for one tabular MLP -> IG -> DT run.

    Fields
    ------
    name : str
        Short dataset name; also the results/<name>/ output folder.
    load_fn : callable
        Returns ``(X, y, feature_names, target_name)`` for the dataset.
    out_dir : str
        Where the JSON report and tree figure are written.
    variance_select_top : int | None
        If set, keep only the top-N highest-variance features (GABA: 1000).
    zscore_features : bool
        Z-score features (only needed when the input is not already scaled).
    hidden_size, dropout, epochs, lr, weight_decay, seed, test_size :
        MLP architecture / training hyperparameters (per-dataset; see the paper).
    ig_n_steps : int
        Integrated-Gradients interpolation steps (50, matching the paper).
    dt_percentile : int
        IG percentile that defines the positive class (90 -> top 10%).
    dt_pos_class_weight : float | None
        Positive-class weight for the tree (4.0 = paper; None = unweighted).
    dt_max_depth, dt_self_exclude :
        Tree depth cap and whether to drop the focus feature before fitting.
    focus_feature : str | None
        Feature whose IG defines the target cells (default: top-ranked).
    expected : dict
        Paper values recorded into the report for at-a-glance comparison.
    device : str
        "auto" | "mps" | "cuda" | "cpu".
    """

    name: str
    load_fn: Callable[[], tuple]          # -> (X, y, feature_names, target_name)
    out_dir: str
    variance_select_top: Optional[int] = None
    zscore_features: bool = False
    hidden_size: int = 512
    dropout: float = 0.5
    epochs: int = 2000
    lr: float = 2e-4
    weight_decay: float = 1e-3
    seed: int = 11
    test_size: float = 0.2
    ig_n_steps: int = 50
    dt_percentile: int = 90               # top 10% -> positive class
    dt_pos_class_weight: Optional[float] = 4.0
    dt_max_depth: int = 4
    dt_self_exclude: bool = True
    focus_feature: Optional[str] = None   # default: top-ranked IG feature
    expected: dict = field(default_factory=dict)
    device: str = "auto"


def _standardize(X):
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd[sd < 1e-8] = 1.0
    return ((X - mu) / sd).astype(np.float32)


def run_pipeline(cfg: PipelineConfig) -> dict:
    """Run the full MLP -> IG -> decision-tree pipeline for one dataset.

    Loads the data, (optionally) selects/z-scores features, trains an
    ``MLPRegression`` against a linear baseline, computes Integrated Gradients,
    ranks features, then fits a decision tree on the top-10%-IG cells of the
    focus feature and extracts the leaf rules. Writes
    ``results/<name>/<name>_report.json`` and a tree figure, and returns the
    report dict.
    """
    os.makedirs(cfg.out_dir, exist_ok=True)
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    print(f"[{cfg.name}] device = {describe_device(device)}")

    X, y, feat_names, target_name = cfg.load_fn()
    if X is None:
        raise FileNotFoundError(
            f"[{cfg.name}] distilled data not found. The repository ships the "
            f"pre-distilled inputs under data/{cfg.name}/; if they are missing, "
            f"regenerate them with data/preprocessing/distill_*.py.")
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32).ravel()
    feat_names = list(feat_names)

    # optional variance-based gene selection (e.g. GABA: top 1000 of 1252)
    if cfg.variance_select_top and cfg.variance_select_top < X.shape[1]:
        order = np.argsort(X.var(axis=0))[::-1][:cfg.variance_select_top]
        order = np.sort(order)
        X = X[:, order]
        feat_names = [feat_names[i] for i in order]
        print(f"[{cfg.name}] selected top {cfg.variance_select_top} variable features")

    if cfg.zscore_features:
        X = _standardize(X)

    print(f"[{cfg.name}] X={X.shape}  target={target_name!r}")

    # ---- train MLP + linear baseline on the same split ----
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=cfg.test_size,
                                           random_state=cfg.seed)
    mlp = MLPRegression(X.shape[1], cfg.hidden_size, cfg.dropout)
    mlp = train_mlp(mlp, Xtr, ytr, device=device, n_epochs=cfg.epochs,
                    lr=cfg.lr, weight_decay=cfg.weight_decay, log_every=500)
    mlp_pred = predict(mlp, Xte, device)
    mlp_metrics = regression_metrics(yte, mlp_pred)

    lin = SKLinear().fit(Xtr, ytr)
    lin_metrics = regression_metrics(yte, lin.predict(Xte))
    print(f"[{cfg.name}] MLP r={mlp_metrics['pearson_r']:.4f}  "
          f"linear r={lin_metrics['pearson_r']:.4f}")

    # ---- Integrated Gradients on the full dataset ----
    _, attr = compute_ig(mlp, X, device=device, n_steps=cfg.ig_n_steps)
    ranking = ig_ranking(attr, feat_names)
    print(f"[{cfg.name}] top IG features: {[(n, round(s,3)) for n,s in ranking[:6]]}")

    # ---- decision tree on top-10% IG of the focus feature ----
    focus = cfg.focus_feature or ranking[0][0]
    focus_idx = feat_names.index(focus)
    labels, thr = label_from_ig(attr[:, focus_idx], cfg.dt_percentile)

    if cfg.dt_self_exclude:
        keep = [i for i in range(len(feat_names)) if i != focus_idx]
        X_dt = X[:, keep]
        dt_names = [feat_names[i] for i in keep]
    else:
        X_dt, dt_names = X, feat_names

    # Fit the tree on an 80% split (matching the original scripts). We report
    # two precisions: the best-leaf precision is the rule's purity on the fit set
    # (the S/P node counts shown in the paper's tree figures); the held-out
    # precision is the positive-class precision on the unused 20% (a
    # generalization check). The same seed as the MLP keeps the whole pipeline
    # reproducible from one cfg.seed.
    Xtr2, Xte2, ytr2, yte2 = train_test_split(X_dt, labels, test_size=cfg.test_size,
                                              random_state=cfg.seed)
    clf = fit_tree(Xtr2, ytr2, max_depth=cfg.dt_max_depth,
                   pos_class_weight=cfg.dt_pos_class_weight)
    rules = extract_rules(clf, dt_names)
    summary = positive_leaf_summary(rules)
    heldout_precision = float(precision_score(yte2, clf.predict(Xte2),
                                              pos_label=1, zero_division=0))
    print(f"[{cfg.name}] focus={focus!r}  DT positive leaves={summary['n_positive_leaves']}  "
          f"best-leaf precision={summary['best_precision']:.3f}  "
          f"held-out precision={heldout_precision:.3f}")
    for r in rules:
        if r.predicted_class == 1:
            print(f"    - {' AND '.join(r.conditions)}  (prec={r.precision:.3f}, n={r.n_samples})")

    # ---- persist ----
    report = {
        "dataset": cfg.name, "device": describe_device(device), "seed": cfg.seed,
        "n_cells": int(X.shape[0]), "n_features": int(X.shape[1]),
        "target": target_name,
        "mlp": mlp_metrics, "linear": lin_metrics,
        "ig_top_features": [{"feature": n, "mean_abs_attr": s} for n, s in ranking[:20]],
        "dt_focus_feature": focus,
        "dt_positive_leaves": summary["n_positive_leaves"],
        "dt_best_leaf_precision": summary["best_precision"],
        "dt_heldout_precision": heldout_precision,
        "dt_positive_rules": [
            {"conditions": r.conditions, "precision": r.precision, "n": r.n_samples,
             "n_positive": r.n_positive}
            for r in rules if r.predicted_class == 1
        ],
        "expected": cfg.expected,
    }
    with open(os.path.join(cfg.out_dir, f"{cfg.name}_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    _save_tree_figure(clf, dt_names, os.path.join(cfg.out_dir, f"{cfg.name}_tree.pdf"))
    print(f"[{cfg.name}] wrote results to {cfg.out_dir}")
    return report


def _save_tree_figure(clf, feature_names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree
    plt.figure(figsize=(32, 16))
    plot_tree(clf, filled=True, feature_names=feature_names, fontsize=8)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
