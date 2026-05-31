"""Integrated Gradients (IG) attribution, shared across PITCH pipelines.

Wraps Captum's :class:`~captum.attr.IntegratedGradients` with the conventions
used throughout the paper:

* baseline = zero vector (the population-average state, valid because inputs
  are z-scored during preprocessing);
* ``n_steps = 50`` along the straight-line interpolation path;
* ``multiply_by_inputs=False`` so the raw integrated gradient ``g_i(x)`` is
  returned, and the signed attribution ``G_i(x) = x_i * g_i(x)`` is formed
  explicitly.

Computation runs on whatever device the model lives on (CPU / MPS / CUDA) and
is batched so large single-cell matrices fit in memory.
"""
from __future__ import annotations

import numpy as np
import torch
from captum.attr import IntegratedGradients


def compute_ig(model, X, *, device, n_steps: int = 50, baseline=None,
               additional_forward_args=None, batch_size: int = 4096):
    """Compute IG attributions for every row of ``X``.

    Parameters
    ----------
    model : torch.nn.Module
        Trained model in eval mode.  Its forward must return a scalar per row.
    X : array-like or torch.Tensor, shape (n_cells, n_features)
    device : torch.device
    n_steps : int
        Interpolation steps (default 50, matching the paper).
    baseline : array-like or None
        IG baseline; ``None`` uses the zero vector (population average after
        z-scoring).
    additional_forward_args : tuple or None
        Extra positional args passed to ``model.forward`` (e.g. EGF indices).
    batch_size : int
        Rows per IG call; keeps peak memory bounded on large datasets.

    Returns
    -------
    g : np.ndarray
        Integrated gradients ``g_i(x)`` (model="multiply_by_inputs=False").
    attr : np.ndarray
        Signed attribution ``G_i(x) = x_i * g_i(x)``.
    """
    model.eval()
    if not torch.is_tensor(X):
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    X = X.to(device)

    ig = IntegratedGradients(model, multiply_by_inputs=False)
    g_chunks = []
    for start in range(0, X.shape[0], batch_size):
        xb = X[start:start + batch_size].clone().requires_grad_(True)
        kwargs = {"n_steps": n_steps}
        if baseline is not None:
            bl = torch.as_tensor(np.asarray(baseline), dtype=torch.float32, device=device)
            kwargs["baselines"] = bl
        if additional_forward_args is not None:
            args = tuple(a[start:start + batch_size] if torch.is_tensor(a) else a
                         for a in additional_forward_args)
            kwargs["additional_forward_args"] = args
        gb = ig.attribute(xb, **kwargs)
        g_chunks.append(gb.detach().cpu())

    g = torch.cat(g_chunks, dim=0)
    attr = (X.detach().cpu() * g).numpy()
    return g.numpy(), attr


def ig_ranking(attr, feature_names=None):
    """Rank features by mean absolute attribution (descending)."""
    mean_abs = np.mean(np.abs(attr), axis=0)
    order = np.argsort(mean_abs)[::-1]
    if feature_names is None:
        feature_names = [f"Feature_{i}" for i in range(attr.shape[1])]
    return [(feature_names[i], float(mean_abs[i])) for i in order]
