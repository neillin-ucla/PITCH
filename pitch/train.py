"""Shared MLP training loops (full-batch, GPU-aware).

The original per-dataset scripts each re-implemented the same full-batch Adam
loop with a hardcoded ``device = torch.device("cpu")``.  These helpers
centralise that loop and run on whatever device is passed in (CPU / MPS /
CUDA), which is the main source of the speed-up for the large datasets.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _to_tensor(a, device, dtype=torch.float32):
    if torch.is_tensor(a):
        return a.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=device)


def train_mlp(model, X_train, y_train, *, device, n_epochs=40000, lr=2e-4,
              weight_decay=2e-3, log_every=500, verbose=True):
    """Full-batch Adam training for a single-output regressor.

    Mirrors the published recipe (full-batch, no early stopping by default)
    but executes on ``device``.  Returns the trained model.
    """
    model = model.to(device)
    Xt = _to_tensor(X_train, device)
    yt = _to_tensor(y_train, device).squeeze()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        pred = model(Xt).reshape(-1)
        loss = criterion(pred, yt.reshape(-1))
        loss.backward()
        optimizer.step()
        if verbose and (epoch + 1) % log_every == 0:
            print(f"  epoch {epoch + 1}/{n_epochs}  loss={loss.item():.4f}")
    return model


def train_multi_mlp(model, X_train, y_train, egf_train, *, device, n_epochs=40000,
                    lr=2e-4, weight_decay=2e-3, log_every=500, verbose=True):
    """Full-batch Adam training for the EGF condition-specific MLP."""
    model = model.to(device)
    Xt = _to_tensor(X_train, device)
    yt = _to_tensor(y_train, device).squeeze()
    et = _to_tensor(egf_train, device, dtype=torch.long)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for epoch in range(n_epochs):
        optimizer.zero_grad()
        pred = model(Xt, et).reshape(-1)
        loss = criterion(pred, yt.reshape(-1))
        loss.backward()
        optimizer.step()
        if verbose and (epoch + 1) % log_every == 0:
            print(f"  epoch {epoch + 1}/{n_epochs}  loss={loss.item():.4f}")
    return model


@torch.no_grad()
def predict(model, X, device, additional_forward_args=None):
    """Run a trained model in eval mode and return CPU numpy predictions."""
    model.eval()
    Xt = _to_tensor(X, device)
    if additional_forward_args is not None:
        args = tuple(_to_tensor(a, device, dtype=torch.long) if not torch.is_tensor(a) else a
                     for a in additional_forward_args)
        out = model(Xt, *args)
    else:
        out = model(Xt)
    return out.detach().cpu().numpy().squeeze()
