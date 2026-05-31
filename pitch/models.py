"""Neural-network architectures used by the PITCH framework.

Note on biases
--------------
These layers use PyTorch's default ``nn.Linear`` (bias enabled, initialised to
zero). The manuscript's compact ``f(X) = σ(X W0) W1`` notation does not write out
the bias term; pass ``no_bias=True`` to construct the layers without biases.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _init_linear(layer: nn.Linear) -> None:
    nn.init.xavier_uniform_(layer.weight)
    if layer.bias is not None:
        nn.init.constant_(layer.bias, 0.0)


class LinearRegression(nn.Module):
    """Single linear layer baseline (multilinear regression)."""

    def __init__(self, input_size: int, no_bias: bool = False):
        super().__init__()
        self.linear = nn.Linear(input_size, 1, bias=not no_bias)
        _init_linear(self.linear)

    def forward(self, x):
        return self.linear(x).squeeze()

    def initialize(self):
        _init_linear(self.linear)


class MLPRegression(nn.Module):
    """Two-layer MLP regressor: input -> hidden (ReLU, dropout) -> 1."""

    def __init__(self, input_size: int, hidden_size: int, dropout: float,
                 no_bias: bool = False):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size, bias=not no_bias)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(hidden_size, 1, bias=not no_bias)
        self.initialize()

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x.squeeze()

    def initialize(self):
        _init_linear(self.fc1)
        _init_linear(self.fc2)


class MultiMLPRegression(nn.Module):
    """Condition-specific MLP used for the EGF titration.

    The shared MLP emits a ``n_models``-dim latent vector; an embedding table
    keyed by EGF condition (``egf_idx``) supplies a per-condition weight vector,
    and the scalar prediction is their dot product.  This isolates
    condition-agnostic phenotypes in the shared weights while the embedding
    captures dose-specific scaling.
    """

    def __init__(self, input_size: int, hidden_size: int, n_models: int,
                 n_egf: int, dropout: float, device, no_bias: bool = False):
        super().__init__()
        self.dev = device
        self.fc1 = nn.Linear(input_size, hidden_size, bias=not no_bias)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.fc2 = nn.Linear(hidden_size, n_models, bias=not no_bias)
        self.emb = nn.Embedding(n_egf, n_models)
        self.initialize()

    def forward(self, x, egf_idx):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        if not torch.is_tensor(egf_idx):
            egf_idx = torch.as_tensor(egf_idx)
        coef = self.emb(egf_idx.to(device=self.dev, dtype=torch.long))
        return torch.sum(x * coef, dim=1)

    def initialize(self):
        _init_linear(self.fc1)
        _init_linear(self.fc2)
        nn.init.xavier_uniform_(self.emb.weight)


class MultiLinearRegression(nn.Module):
    """Linear counterpart of :class:`MultiMLPRegression` for the EGF baseline."""

    def __init__(self, input_size: int, n_models: int, n_egf: int,
                 dropout: float, device, no_bias: bool = False):
        super().__init__()
        self.dev = device
        self.linear = nn.Linear(input_size, n_models, bias=not no_bias)
        self.emb = nn.Embedding(n_egf, n_models)
        self.dropout = nn.Dropout(p=dropout)
        self.initialize()

    def forward(self, x, egf_idx):
        x = self.linear(x)
        if not torch.is_tensor(egf_idx):
            egf_idx = torch.as_tensor(egf_idx)
        coef = self.emb(egf_idx.to(device=self.dev, dtype=torch.long))
        coef = self.dropout(coef)
        return torch.sum(x * coef, dim=1)

    def initialize(self):
        _init_linear(self.linear)
        nn.init.xavier_uniform_(self.emb.weight)


class SyntheticMLP(nn.Module):
    """Three-layer MLP used for the synthetic ground-truth validation.

    Kept separate from :class:`MLPRegression` because the synthetic experiment
    deliberately uses a deeper network (two hidden layers) to fit the analytic
    target function ``f = 2x0 - 3 x1^2 + 5 sigma(x2) sigma(x1 + x3)``.
    """

    def __init__(self, input_dim: int = 4, hidden_dim: int = 256, output_dim: int = 1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
