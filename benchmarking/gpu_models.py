"""
gpu_models.py

Torch-backed estimators that implement the sklearn fit(X, y) / predict(X)
interface and run on the device passed at construction (CUDA, MPS, or CPU).

Used by benchmark_models.make_sklearn_model_templates(..., gpu_device=...) to
replace CPU-only sklearn estimators whose cost is dominated by dense linear
algebra (KNN distance matrix, kernel method Gram matrix).

Two estimators:

  GPUKNeighborsRegressor
      Distance-weighted k-nearest-neighbours. Pairwise distances and top-k
      selection on GPU. Identical algorithm to sklearn KNeighborsRegressor
      with metric='euclidean' (results match up to floating-point noise).

  GPUNystroemKernelRidge
      Kernel ridge regression with the RBF kernel approximated by a Nyström
      feature map (n_components anchor points). All dense linear algebra
      (kernel evaluation, eigen decomposition of the m×m anchor Gram, ridge
      solve) runs on the GPU where possible; eigh is done on CPU and moved
      back to GPU because MPS's eigh support has historically been flaky.
      This is a *kernel method baseline* — it plays the same role as SVR
      (RBF) in the benchmark but uses a different loss (squared vs
      ε-insensitive), so it is reported under its own name.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.base import BaseEstimator, RegressorMixin


def _to_tensor(a, device, dtype=torch.float32):
    t = torch.as_tensor(np.ascontiguousarray(a), dtype=dtype)
    return t.to(device)


class GPUKNeighborsRegressor(BaseEstimator, RegressorMixin):
    """Distance-weighted k-NN with the distance matrix computed on the GPU.

    Parameters
    ----------
    n_neighbors : int
    weights : 'uniform' | 'distance'
    device : torch.device | str | None
        If None, runs on CPU (defeats the purpose, but defined for safety).
    batch_size : int
        Number of test rows per chunk when computing distances, so the
        (batch, n_train) distance matrix fits in memory.
    """

    def __init__(self, n_neighbors=20, weights='distance',
                 device=None, batch_size=2048, epsilon=1e-12):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.device = device
        self.batch_size = batch_size
        self.epsilon = epsilon

    def _resolved_device(self):
        if self.device is None:
            return torch.device('cpu')
        return (self.device if isinstance(self.device, torch.device)
                else torch.device(self.device))

    def fit(self, X, y):
        """Fit the estimator (sklearn-compatible API)."""
        dev = self._resolved_device()
        self._device_ = dev
        self.X_tr_ = _to_tensor(X, dev)
        self.y_tr_ = _to_tensor(y, dev).reshape(-1)
        self.x_tr_sq_ = (self.X_tr_ ** 2).sum(dim=1, keepdim=True)  # (n, 1)
        return self

    def predict(self, X):
        """Predict for X on the configured device, returning a CPU numpy array."""
        dev = self._device_
        X_te = _to_tensor(X, dev)
        n_te = X_te.shape[0]
        k = int(self.n_neighbors)
        use_dist = (self.weights == 'distance')
        x_te_sq = (X_te ** 2).sum(dim=1, keepdim=True)  # (n_te, 1)
        preds = []
        for i in range(0, n_te, int(self.batch_size)):
            j = min(i + int(self.batch_size), n_te)
            xte = X_te[i:j]
            xte_sq = x_te_sq[i:j]
            # |a - b|^2 = a^2 + b^2 - 2 a·b
            d2 = xte_sq + self.x_tr_sq_.T - 2.0 * xte @ self.X_tr_.T
            d2.clamp_(min=0.0)
            topk_d2, topk_idx = torch.topk(d2, k, dim=1, largest=False)
            topk_y = self.y_tr_[topk_idx]
            if use_dist:
                w = 1.0 / (torch.sqrt(topk_d2) + float(self.epsilon))
                pred = (w * topk_y).sum(dim=1) / w.sum(dim=1)
            else:
                pred = topk_y.mean(dim=1)
            preds.append(pred.detach().cpu().numpy())
        return np.concatenate(preds)


class GPUNystroemKernelRidge(BaseEstimator, RegressorMixin):
    """Nyström-RBF kernel ridge regression on GPU.

    RBF kernel:   K(x, y) = exp(-gamma * ||x - y||^2)
    Anchors:       m randomly-sampled training rows (n_components).
    Nyström map:   phi(x) = K(x, anchors) @ V @ diag(s)^(-1/2)
                   where  K_mm = V diag(s) V^T  is the eigen-decomposition
                   of the anchor Gram (eigh on CPU for portability).
    Ridge fit:     w = (phi^T phi + alpha I)^(-1) phi^T y  (solved on GPU).
    Predict:       y_hat = phi(X_new) @ w.

    Parameters
    ----------
    n_components : int
        Number of Nyström anchor points. Larger → tighter RBF approximation,
        quadratic memory in n_components. 1024 is a strong default for
        datasets with n ~ 25k.
    gamma : float | None
        If None, uses sklearn's 'scale' convention: 1 / (n_features * X.var()).
    alpha : float
        Ridge regularization.
    random_state : int | None
    device : torch.device | str | None
    batch_size : int
        Chunk size when building the (n × m) cross-kernel.
    """

    def __init__(self, n_components=1024, gamma=None, alpha=1.0,
                 random_state=None, device=None, batch_size=4096):
        self.n_components = n_components
        self.gamma = gamma
        self.alpha = alpha
        self.random_state = random_state
        self.device = device
        self.batch_size = batch_size

    def _resolved_device(self):
        if self.device is None:
            return torch.device('cpu')
        return (self.device if isinstance(self.device, torch.device)
                else torch.device(self.device))

    def _rbf_chunked(self, A, B, gamma):
        """Chunked RBF kernel: A (n, d) × B (m, d) -> (n, m)."""
        a_sq = (A ** 2).sum(dim=1, keepdim=True)
        b_sq = (B ** 2).sum(dim=1, keepdim=True)
        parts = []
        bs = int(self.batch_size)
        for i in range(0, A.shape[0], bs):
            j = min(i + bs, A.shape[0])
            d2 = a_sq[i:j] + b_sq.T - 2.0 * A[i:j] @ B.T
            d2.clamp_(min=0.0)
            parts.append(torch.exp(-gamma * d2))
        return torch.cat(parts, dim=0)

    def fit(self, X, y):
        """Fit the estimator (sklearn-compatible API)."""
        dev = self._resolved_device()
        self._device_ = dev
        rng = np.random.default_rng(self.random_state)
        X_t = _to_tensor(X, dev)
        y_t = _to_tensor(y, dev).reshape(-1)
        n, d = X_t.shape

        # 'scale' gamma: 1 / (n_features * X.var()).
        if self.gamma is None:
            var = float(X_t.var().item())
            gamma = 1.0 / (d * var) if var > 0 else 1.0 / d
        else:
            gamma = float(self.gamma)
        self._gamma_ = gamma

        # Nyström anchors.
        m = min(int(self.n_components), n)
        anchor_idx = rng.choice(n, size=m, replace=False)
        anchors = X_t[torch.as_tensor(anchor_idx, device=dev, dtype=torch.long)]
        self._anchors_ = anchors

        # K_mm (m, m) on GPU, eigh on CPU (MPS eigh has been unreliable
        # historically; m is only ~1024 so CPU is fine).
        K_mm = self._rbf_chunked(anchors, anchors, gamma)
        K_mm = 0.5 * (K_mm + K_mm.T)
        eigvals_cpu, eigvecs_cpu = torch.linalg.eigh(K_mm.detach().cpu())
        # Keep positive eigenvalues above a small relative threshold.
        thresh = max(float(eigvals_cpu.max().item()) * 1e-10, 1e-10)
        keep = eigvals_cpu > thresh
        eigvals = eigvals_cpu[keep].to(dev)
        eigvecs = eigvecs_cpu[:, keep].to(dev)
        self._nystroem_norm_ = eigvecs / torch.sqrt(eigvals).unsqueeze(0)

        # Phi = K_nm @ nystroem_norm  → (n, r).
        K_nm = self._rbf_chunked(X_t, anchors, gamma)
        phi = K_nm @ self._nystroem_norm_
        r_dim = phi.shape[1]

        # Ridge closed form: (phi^T phi + alpha I) w = phi^T y.
        gram = phi.T @ phi + float(self.alpha) * torch.eye(r_dim, device=dev)
        rhs = phi.T @ y_t
        try:
            self._w_ = torch.linalg.solve(gram, rhs)
        except Exception:
            # Fallback: solve on CPU if MPS linalg.solve fails.
            self._w_ = torch.linalg.solve(
                gram.detach().cpu(), rhs.detach().cpu()).to(dev)
        return self

    def predict(self, X):
        """Predict for X on the configured device, returning a CPU numpy array."""
        dev = self._device_
        X_t = _to_tensor(X, dev)
        K = self._rbf_chunked(X_t, self._anchors_, self._gamma_)
        phi = K @ self._nystroem_norm_
        return (phi @ self._w_).detach().cpu().numpy()
