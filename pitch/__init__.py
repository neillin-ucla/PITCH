"""PITCH — Parsing Integrated-gradients and Trees to Create Hypotheses.

Shared library for the MLP + Integrated Gradients + Decision Tree pipeline.
Import the pieces you need:

    from pitch.device import pick_device, set_seed
    from pitch.models import MLPRegression, MultiMLPRegression, SyntheticMLP
    from pitch.train import train_mlp, train_multi_mlp, predict
    from pitch.ig import compute_ig, ig_ranking
    from pitch.tree import label_from_ig, fit_tree, extract_rules
    from pitch.metrics import regression_metrics
"""
from __future__ import annotations

__all__ = [
    "device", "models", "train", "ig", "tree", "metrics",
]
__version__ = "1.0.0"
