#!/usr/bin/env python3
"""EGF -> pERK pipeline: the framework's centerpiece.

Trains a condition-specific (EGF-encoder) MLP to predict single-cell pERK
across a 6-point EGF titration, then runs Integrated Gradients and a decision
tree to extract the mechanobiology logic gating ERK activation.

Expected (paper):
    * MLP > linear at sub-saturating EGF (1 & 10 ng/mL); ~equal at 100 ng/mL
    * IG top features at 10 ng/mL: Actin and EEA1
    * DT on 22 mechanobiology features (Actin self-excluded), top-10% Actin IG:
      Paxillin / YAP / PCNA primary splits, best-leaf precision ~90.5%
    * negative control (bottom-10% Actin IG): tree fails to converge, precision ~53%

Recipe (raw_scripts/EGF): MultiMLPRegression(510 -> 256 hidden -> n_models=6,
n_egf=6, dropout 0.5), full-batch Adam 40000 epochs, lr 2e-4, wd 2e-3, seed 42.
IG: 20,000 cells/condition, n_steps=50, multiply_by_inputs=False, zero baseline.

The EGF condition-encoder width is the ``n_models`` argument (the shared latent
that the six dose embeddings index into); this implementation uses n_models=6.
It is a single parameter you can change.

Usage:
    python run_egf.py [--device auto] [--epochs 40000] [--conc-idx 3]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LinearRegression as SKLinear
from sklearn.metrics import precision_score
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from pitch.device import pick_device, set_seed, describe_device  # noqa: E402
from pitch.models import MultiMLPRegression  # noqa: E402
from pitch.train import train_multi_mlp, predict  # noqa: E402
from pitch.ig import compute_ig, ig_ranking  # noqa: E402
from pitch.tree import fit_tree, extract_rules, positive_leaf_summary  # noqa: E402
from pitch.metrics import regression_metrics  # noqa: E402

DATA_DIR = os.path.join(REPO_ROOT, "data", "egf")
OUT = os.path.join(REPO_ROOT, "results", "egf")
CONCENTRATION = [0, 1, 6.25, 10, 25, 100]
TARGET = "pERK"

# Curated 22-feature mechanobiology panel: the 23 indices from the original
# feature space, with the focus feature (Actin, idx 75) self-excluded at DT
# time.  Indices are into the 510-feature z-scored matrix.
MECHANO_IDX = [0, 1, 7, 13, 14, 20, 25, 26, 32, 37, 38, 44, 50, 51, 57, 63, 67,
               75, 101, 102, 110, 134, 151]
FOCUS_IDX = 75   # Cytoplasm Intensity mean Actin


def load():
    """Load distilled EGF features + metadata; return (X, pERK y, EGF condition index, feature names)."""
    feats = np.load(os.path.join(DATA_DIR, "egf_features_z510.npy"))
    meta = np.load(os.path.join(DATA_DIR, "egf_meta.npz"), allow_pickle=True)
    egf_idx = meta["egf_idx"].astype(np.int64)
    resp_names = list(meta["response_names"])
    y = meta["responses"][:, resp_names.index(TARGET)].astype(np.float32)
    feat_names = open(os.path.join(DATA_DIR, "feature_names.txt")).read().splitlines()
    return feats.astype(np.float32), y, egf_idx, feat_names


def main():
    """Train the EGF-encoder MLP, run IG at the chosen dose, and extract the 22-feature mechanobiology decision tree."""
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--epochs", type=int, default=40000)
    p.add_argument("--conc-idx", type=int, default=3, help="3 = 10 ng/mL")
    p.add_argument("--ig-cells", type=int, default=20000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--from-cache", action="store_true",
                   help="skip 40k-epoch training + IG; reuse the cached model "
                        "and attributions to re-run only the decision tree")
    args = p.parse_args()

    os.makedirs(OUT, exist_ok=True)
    set_seed(args.seed)
    device = pick_device(args.device)
    print(f"[egf] device = {describe_device(device)}")

    X, y, egf_idx, feat_names = load()
    print(f"[egf] X={X.shape}  target={TARGET}  (6 EGF conditions)")
    ci = args.conc_idx
    model_path = os.path.join(OUT, "egf_model.pth")
    attr_path = os.path.join(OUT, f"egf_ig_{CONCENTRATION[ci]:g}ngml.npz")

    if args.from_cache and os.path.exists(model_path) and os.path.exists(attr_path):
        # ---- reuse cached model + attributions; re-run only the DT ----
        print(f"[egf] loading cached model + IG from {OUT}")
        z = np.load(attr_path, allow_pickle=True)
        attr, Xc = z["attr"], z["Xc"]
        per_conc = json.loads(str(z["per_conc"]))
    else:
        # ---- train EGF-encoder MLP on all conditions jointly ----
        Xtr, Xte, ytr, yte, etr, ete = train_test_split(
            X, y, egf_idx, test_size=0.2, random_state=args.seed)
        model = MultiMLPRegression(X.shape[1], hidden_size=256, n_models=6,
                                   n_egf=6, dropout=0.5, device=device)
        model = train_multi_mlp(model, Xtr, ytr, etr, device=device,
                                n_epochs=args.epochs, lr=2e-4, weight_decay=2e-3,
                                log_every=2000)
        mlp_pred = predict(model, Xte, device, additional_forward_args=(ete,))

        # ---- per-concentration MLP vs linear (MLP wins at 1 & 10 ng/mL) ----
        per_conc = {}
        for cj, conc in enumerate(CONCENTRATION):
            m = ete == cj
            if m.sum() < 10:
                continue
            mlp_r = regression_metrics(yte[m], mlp_pred[m])["pearson_r"]
            tr = etr == cj
            lin = SKLinear().fit(Xtr[tr], ytr[tr])
            lin_r = regression_metrics(yte[m], lin.predict(Xte[m]))["pearson_r"]
            per_conc[str(conc)] = {"mlp_r": mlp_r, "linear_r": lin_r,
                                   "n_test": int(m.sum())}
            print(f"  {conc:>6} ng/mL: MLP r={mlp_r:.3f}  linear r={lin_r:.3f}  "
                  f"(MLP wins: {mlp_r > lin_r})")

        # ---- Integrated Gradients at the chosen concentration ----
        sel = np.where(egf_idx == ci)[0]
        rng = np.random.RandomState(args.seed)
        take = rng.choice(sel, min(args.ig_cells, len(sel)), replace=False)
        Xc = X[take]
        egf_const = torch.full((Xc.shape[0],), ci, dtype=torch.long)
        _, attr = compute_ig(model, Xc, device=device, n_steps=50,
                             additional_forward_args=(egf_const,))
        # cache model + attributions so the DT can be re-run without retraining
        torch.save(model.state_dict(), model_path)
        np.savez_compressed(attr_path, attr=attr, Xc=Xc,
                            per_conc=json.dumps(per_conc))

    ranking = ig_ranking(attr, feat_names)
    print(f"[egf] IG top features @ {CONCENTRATION[ci]} ng/mL: "
          f"{[(n, round(s,3)) for n,s in ranking[:6]]}")

    # ---- decision tree on the 22-feature mechanobiology panel ----
    dt_idx = [i for i in MECHANO_IDX if i != FOCUS_IDX]
    dt_names = [feat_names[i] for i in dt_idx]
    X_dt = Xc[:, dt_idx]
    focus_attr = attr[:, FOCUS_IDX]

    def run_dt(positive_high: bool, pos_weight):
        """Label the top-10% (or bottom-10%) Actin-IG cells and fit/evaluate a
        tree, returning (clf, rules, leaf summary, held-out positive precision)."""
        thr = np.percentile(focus_attr, 90 if positive_high else 10)
        labels = (focus_attr > thr) if positive_high else (focus_attr < thr)
        labels = labels.astype(int)
        Xa, Xb, ya, yb = train_test_split(X_dt, labels, test_size=0.2,
                                          random_state=args.seed)
        clf = fit_tree(Xa, ya, max_depth=4, max_leaf_nodes=14,
                       min_samples_leaf=5, pos_class_weight=pos_weight)
        rules = extract_rules(clf, dt_names)
        # held-out positive-class precision: the generalization metric that
        # distinguishes a real target zone (high) from the control (~chance).
        test_prec = precision_score(yb, clf.predict(Xb), pos_label=1, zero_division=0)
        return clf, rules, positive_leaf_summary(rules), float(test_prec)

    # main: top-10% Actin attribution, paper's 4x positive-class weight (and the
    # figure-code's no-weight setting for completeness). We report two numbers:
    #   * best target-leaf precision   -> the paper's ~90.5% per-node label
    #   * held-out classifier precision -> generalization; the control's collapse
    #     to ~0.53 is what "the classifier failed to converge" means.
    results, results_test, control, control_test = {}, {}, {}, {}
    for tag, w in [("classweight4", 4.0), ("classweight_none", None)]:
        _, _, summ, tprec = run_dt(True, w)
        results[tag], results_test[tag] = summ["best_precision"], tprec
        _, _, neg, ntprec = run_dt(False, w)
        control[tag], control_test[tag] = neg["best_precision"], ntprec
        print(f"[egf] DT ({tag}): best-leaf prec={summ['best_precision']:.3f}  "
              f"held-out prec={tprec:.3f}  ||  control held-out prec={ntprec:.3f}")

    # paper's setting is the 4x class weight (Methods); dump its target-zone rules
    clf, rules, summ, _ = run_dt(True, 4.0)
    for r in rules:
        if r.predicted_class == 1:
            print(f"    + {' AND '.join(r.conditions)}  (prec={r.precision:.3f}, n={r.n_samples})")
    # ---- persist ----
    report = {
        "dataset": "egf", "device": describe_device(device), "seed": args.seed,
        "concentration_ng_ml": CONCENTRATION[ci],
        "per_concentration_mlp_vs_linear": {str(k): v for k, v in per_conc.items()},
        "ig_top_features": [{"feature": n, "mean_abs_attr": s} for n, s in ranking[:20]],
        "dt_focus": feat_names[FOCUS_IDX],
        "dt_best_leaf_precision_classweight4": results["classweight4"],
        "dt_best_leaf_precision_classweight_none": results["classweight_none"],
        "dt_heldout_precision_classweight4": results_test["classweight4"],
        "dt_heldout_precision_classweight_none": results_test["classweight_none"],
        "negative_control_heldout_classweight4": control_test["classweight4"],
        "negative_control_heldout_classweight_none": control_test["classweight_none"],
        "dt_positive_rules": [
            {"conditions": r.conditions, "precision": r.precision, "n": r.n_samples}
            for r in rules if r.predicted_class == 1
        ],
        "expected": {
            "mlp_gt_linear_at": "1 & 10 ng/mL",
            "ig_top": "Actin, EEA1",
            "dt_best_leaf_precision": "~0.905 (paper best target-zone node)",
            "negative_control_precision": "~0.53 (classifier fails)",
        },
    }
    with open(os.path.join(OUT, "egf_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    plt.figure(figsize=(36, 16))
    plot_tree(clf, filled=True, feature_names=dt_names, fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "egf_tree.pdf"))
    plt.close()
    print(f"[egf] wrote results to {OUT}")


if __name__ == "__main__":
    main()
