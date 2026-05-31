"""Regression metrics used to evaluate MLP fits against the paper."""
from __future__ import annotations

import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import r2_score


def regression_metrics(y_true, y_pred) -> dict:
    """Pearson r, R^2 and RMSE; r is guarded against constant predictions."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    if np.std(y_pred) < 1e-12 or np.std(y_true) < 1e-12:
        r = float("nan")
    else:
        r = float(pearsonr(y_true, y_pred)[0])
    return {"pearson_r": r, "r2": float(r2_score(y_true, y_pred)), "rmse": rmse}
