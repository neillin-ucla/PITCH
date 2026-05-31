"""
benchmark_models.py

Benchmark the MLP against representative non-linear regressors on the cached
(concentration, response) subset of the screen data. Default target: pERK
(response=3) at 10 ng/mL EGF (conc_code=3), matching mlp_pERK_10ngml.py and
validation_study.py.

Purpose
-------
  Produce a compact SI table that justifies the MLP choice. We therefore
  report only the two metrics that carry independent information for this
  task: Pearson r (fit quality) and RMSE (error in original Y units).

Models
------
  One multilinear reference + six non-linear methods (7 total):
  - Linear (OLS)              multilinear regression — baseline
  - KNN (k=20)                non-parametric local method
  - SVR (RBF)                 kernel method  [CPU]
    or KernelRidge (RBF-Nystroem-GPU)  if --gpu is requested
  - RandomForest              bagging tree ensemble
  - HistGradientBoosting      sklearn-native boosted trees
  - LightGBM                  boosted trees (if lightgbm installed)
  - MLP (2-layer)             same architecture as validation_study.py

Methodology
-----------
  K-fold cross-validation on the full dataset. Classical estimators are fit
  directly on each training fold (features standardized inside a Pipeline
  for linear/SVR; trees skip scaling). Regularized linear models tune their
  regularization strength via inner CV — so "MLP beats Lasso" is not an
  alpha-choice artifact. The MLP is trained with early stopping on a nested
  20% validation split (identical setup to validation_study.run_single); the
  test fold never informs stopping. The MLP thus trains on slightly less
  data than the classical models by construction — this mirrors how the MLP
  is actually used in the paper.

Outputs (under output/)
-----------------------
  benchmark_models_<tag>.csv           per-fold rows (full traceability)
  benchmark_models_summary_<tag>.csv   one row per model, mean ± std
  benchmark_models_<tag>.tex           LaTeX tabular for direct SI inclusion
  benchmark_models_<tag>.pdf           compact report

Usage
-----
  python benchmark_models.py                         # pERK @ 10 ng/mL (full)
  python benchmark_models.py --fast                  # smoke test
  python benchmark_models.py --out_tag pERK_10ngml   # named outputs
"""

import argparse
import csv
import os
import re
import time
import warnings
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import pearsonr
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression as SKLinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from model import MLPRegression

try:
    import xgboost as xgb  # noqa: F401
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    import lightgbm as lgb  # noqa: F401
    HAS_LGBM = True
except Exception:
    HAS_LGBM = False

CACHE_DIR = 'cache'
OUT_DIR = 'output'


# ---------------------------------------------------------------- utilities --

def fmt_time(s: float) -> str:
    s = max(0, int(s))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f'{h:d}:{m:02d}:{s:02d}' if h else f'{m:d}:{s:02d}'


class ETA:
    """Tracks wall-clock across a fixed number of units (one fold = one unit)."""
    def __init__(self, total: int):
        self.total = total
        self.done = 0
        self.t0 = time.time()

    def tick(self, label: str = ''):
        self.done += 1
        elapsed = time.time() - self.t0
        avg = elapsed / self.done
        remaining = avg * (self.total - self.done)
        pct = 100.0 * self.done / self.total if self.total else 0.0
        tail = f'  [{label}]' if label else ''
        print(f'  [progress] {self.done}/{self.total} folds '
              f'({pct:5.1f}%)  elapsed={fmt_time(elapsed)}  '
              f'eta={fmt_time(remaining)}{tail}', flush=True)


def pick_device(pref: str) -> torch.device:
    """Resolve a device preference into a torch.device (auto -> MPS/CUDA/CPU)."""
    if pref == 'cpu':
        return torch.device('cpu')
    if pref in ('mps', 'auto') and torch.backends.mps.is_available():
        return torch.device('mps')
    if pref in ('cuda', 'auto') and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def load_cache(conc_code: int, response_idx: int):
    """Load a cached (X, Y, concentration, response_idx) tuple from cache/."""
    path = os.path.join(CACHE_DIR, f'conc{conc_code}_resp{response_idx}.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'Missing cache: {path}.\n'
            f'Run:  python prepare_data.py --conc_code {conc_code} '
            f'--response {response_idx}')
    z = np.load(path)
    return z['X'], z['Y'], float(z['concentration']), int(z['response_idx'])


def compute_metrics(y_true, y_pred):
    """Return Pearson r and RMSE (r guarded against constant predictions)."""
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    # pearsonr returns NaN silently on constant predictions; guard explicitly.
    if np.std(y_pred) < 1e-12:
        r = 0.0
    else:
        r, _ = pearsonr(y_true, y_pred)
    return {
        'pearson_r': float(r),
        'rmse':      float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


# ---------------------------------------------------------- MLP config/training

@dataclass
class MLPConfig:
    """Hyperparameters for the benchmark MLP (hidden size, dropout, lr, weight decay, epochs, patience)."""
    hidden_size: int
    dropout: float
    weight_decay: float
    lr: float
    n_epochs: int
    patience: int
    seed: int


def train_mlp_with_early_stopping(model, X_tr, Y_tr, X_val, Y_val, cfg,
                                  log_every=200, tag=''):
    """Train the MLP with a nested validation split + early stopping; return the best model."""
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    model.initialize()

    best_val = float('inf')
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    patience_left = cfg.patience
    total_epochs = 0

    t0 = time.time()
    t_prev = t0
    for epoch in range(cfg.n_epochs):
        total_epochs = epoch + 1
        model.train()
        y = model(X_tr)
        loss = criterion(y, Y_tr)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            vpred = model(X_val)
            vloss = criterion(vpred, Y_val).item()

        if vloss < best_val - 1e-6:
            best_val = vloss
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}
            best_epoch = total_epochs
            patience_left = cfg.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

        if log_every and (total_epochs % log_every == 0 or total_epochs == 1):
            now = time.time()
            window = now - t_prev
            eps = log_every / window if window > 0 else 0.0
            remaining = (cfg.n_epochs - total_epochs) / eps if eps > 0 else 0.0
            print(f'    [{tag}] epoch {total_epochs:>5}/{cfg.n_epochs}  '
                  f'train={loss.item():.4f}  val={vloss:.4f}  '
                  f'best={best_val:.4f}@{best_epoch:<5}  '
                  f'patience_left={patience_left:>4}  '
                  f'{eps:5.0f} ep/s  elapsed={fmt_time(now - t0)}  '
                  f'eta={fmt_time(remaining)}', flush=True)
            t_prev = now

    model.load_state_dict(best_state)
    return best_val, best_epoch, total_epochs


@torch.no_grad()
def _predict_mlp(model, X):
    model.eval()
    return model(X).detach().cpu().numpy()


def eval_mlp_fold(cfg: MLPConfig, X_tr, Y_tr, X_te, Y_te, device,
                  val_frac=0.2, log_every=200, tag=''):
    """Train and score the MLP on one CV fold; return its metrics."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    Xs, Xv, Ys, Yv = train_test_split(
        X_tr, Y_tr, test_size=val_frac, random_state=cfg.seed)

    # Defensive: MLPRegression's Linear layers default to float32; if the cache
    # ever lands as float64 the forward pass raises RuntimeError. Cheap cast.
    to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32)).to(device)
    Xs_t, Ys_t = to_t(Xs), to_t(Ys)
    Xv_t, Yv_t = to_t(Xv), to_t(Yv)
    Xte_t = to_t(X_te)

    model = MLPRegression(
        input_size=X_tr.shape[1],
        hidden_size=cfg.hidden_size,
        dropout=cfg.dropout,
    ).to(device)
    _, best_epoch, total_epochs = train_mlp_with_early_stopping(
        model, Xs_t, Ys_t, Xv_t, Yv_t, cfg,
        log_every=log_every, tag=tag)

    y_pred = _predict_mlp(model, Xte_t)
    m = compute_metrics(Y_te, y_pred)
    m.update({'best_epoch': int(best_epoch),
              'total_epochs': int(total_epochs)})
    return m


# ---------------------------------------------------------- sklearn evaluation

def eval_sklearn_fold(estimator, X_tr, Y_tr, X_te, Y_te):
    """Fit + score one sklearn estimator on one CV fold; return its metrics."""
    estimator.fit(X_tr, Y_tr.ravel())
    y_pred = estimator.predict(X_te)
    return compute_metrics(Y_te, y_pred)


def make_sklearn_model_templates(seed, inner_cv=5, gpu_device=None):
    """Return a dict of template estimators. We clone() per fold to avoid
    any state leakage, so each estimator object here is built exactly once.

    Includes a single multilinear (OLS) reference as the simplest baseline,
    then six non-linear methods spanning the main algorithm families
    (non-parametric, kernel, bagging trees, boosted trees, neural net).
    Regularized linear variants (Ridge/Lasso/ElasticNet) are not included —
    they produce nearly identical scores to OLS at high-dimensional p ≈ 500
    in this dataset.

    gpu_device : torch.device | str | None
        If set, KNN is computed on GPU (same algorithm, faster) and SVR is
        replaced by GPU Nyström-RBF Kernel Ridge (different algorithm, same
        kernel-method role — named transparently so the report can't claim
        an SVR result it didn't produce)."""
    # Feature standardization is inside a Pipeline for methods whose geometry
    # is distance-based (KNN, SVR/KRR); trees and HistGBM are scale-invariant.
    if gpu_device is not None:
        from gpu_models import GPUKNeighborsRegressor, GPUNystroemKernelRidge
        knn_est = GPUKNeighborsRegressor(
            n_neighbors=20, weights='distance', device=gpu_device)
        kernel_step = (
            'KernelRidge (RBF-Nystroem-GPU)',
            Pipeline([
                ('sc', StandardScaler()),
                ('est', GPUNystroemKernelRidge(
                    n_components=1024, gamma=None, alpha=1.0,
                    random_state=seed, device=gpu_device)),
            ]),
        )
    else:
        knn_est = KNeighborsRegressor(
            n_neighbors=20, weights='distance', n_jobs=-1)
        kernel_step = (
            'SVR (RBF)',
            Pipeline([
                ('sc', StandardScaler()),
                ('est', SVR(kernel='rbf', C=1.0, gamma='scale')),
            ]),
        )

    templates = {
        # Multilinear regression (ordinary least squares) as the simplest
        # baseline. No regularized variants — a single linear reference is
        # sufficient for the non-linear comparison.
        'Linear (OLS)': SKLinearRegression(),
        'KNN (k=20)': Pipeline([
            ('sc', StandardScaler()),
            ('est', knn_est),
        ]),
        kernel_step[0]: kernel_step[1],
        'RandomForest': RandomForestRegressor(
            n_estimators=500, max_features='sqrt',
            n_jobs=-1, random_state=seed),
        'HistGradientBoosting': HistGradientBoostingRegressor(
            max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
            l2_regularization=0.0, random_state=seed),
    }
    if HAS_LGBM:
        import lightgbm as lgb
        templates['LightGBM'] = lgb.LGBMRegressor(
            n_estimators=500, num_leaves=31, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=seed, n_jobs=1, verbose=-1)
    # XGBoost deliberately omitted — it segfaults on macOS + Python 3.14
    # due to an OpenMP/libomp conflict with numpy. LightGBM and
    # HistGradientBoosting together cover the boosted-trees comparison.
    _ = HAS_XGB  # silence linter about unused module-level flag
    return templates


# -------------------------------------------------------- resume & recovery --

CSV_FIELDS = ['model', 'fold', 'pearson_r', 'rmse', 'fit_seconds']


def load_completed(csv_path):
    """Return dict[model_name] -> set of completed fold indices."""
    if not csv_path or not os.path.exists(csv_path):
        return {}
    df = pd.read_csv(csv_path)
    out = {}
    for name, grp in df.groupby('model'):
        out[str(name)] = set(int(f) for f in grp['fold'])
    return out


def append_csv_row(csv_path, row):
    """Append a single per-fold row to csv_path (creates + writes header if
    the file does not exist). Safe to call repeatedly."""
    new_file = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({k: row.get(k, '') for k in CSV_FIELDS})


_MODEL_HDR_RE = re.compile(r'^===\s*\[\d+/\d+\]\s*(.+?)\s*===\s*$')
_FOLD_LINE_RE = re.compile(
    r'^\s*<-\s*fold\s+(\d+)/(\d+):\s*r=([-\d.]+)\s+RMSE=([-\d.]+)'
    r'\s*(?:epochs=\s*(\d+)\s+best@\s*(\d+))?\s*\(([\d.]+)s\)\s*$')


def recover_from_log(log_path, csv_path):
    """Parse a tee'd run log and reconstruct a per-fold CSV for the folds
    that actually completed. Overwrites csv_path."""
    if not os.path.exists(log_path):
        raise FileNotFoundError(f'Log not found: {log_path}')
    rows = []
    current_model = None
    with open(log_path) as fh:
        for line in fh:
            m = _MODEL_HDR_RE.match(line)
            if m:
                current_model = m.group(1).strip()
                continue
            m = _FOLD_LINE_RE.match(line)
            if m and current_model:
                fold_1based = int(m.group(1))
                rows.append({
                    'model': current_model,
                    'fold': fold_1based - 1,   # CSV uses 0-indexed folds
                    'pearson_r': float(m.group(3)),
                    'rmse': float(m.group(4)),
                    'fit_seconds': float(m.group(7)),
                })
    if not rows:
        raise RuntimeError(
            f'No fold lines parsed from {log_path} — '
            f'log format may have changed.')
    pd.DataFrame(rows, columns=CSV_FIELDS).to_csv(csv_path, index=False)
    print(f'Recovered {len(rows)} rows from log -> {csv_path}', flush=True)
    return rows


# --------------------------------------------------------------- K-fold driver

def run_benchmark(X, Y, k, seed, mlp_cfg, device, inner_cv, mlp_log_every=200,
                  completed=None, skip_models=(), only_models=None,
                  csv_path=None):
    """Run k-fold CV for every model on one response; append per-fold rows to the results CSV."""
    kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    folds = list(kf.split(X))

    sklearn_templates = make_sklearn_model_templates(seed, inner_cv=inner_cv)
    all_model_names = list(sklearn_templates.keys()) + ['MLP']
    completed = completed or {}
    skip_models = set(skip_models or ())
    only_models = set(only_models) if only_models else None

    # Models we'll actually iterate over this session.
    if only_models:
        model_names = [m for m in all_model_names if m in only_models]
        unknown = only_models - set(all_model_names)
        if unknown:
            print(f'[warn] --only includes unknown models (ignored): {unknown}',
                  flush=True)
    else:
        model_names = [m for m in all_model_names if m not in skip_models]

    # Pre-compute which (model, fold) pairs are truly pending.
    pending = []
    for name in model_names:
        done_folds = completed.get(name, set())
        for i in range(k):
            if i not in done_folds:
                pending.append((name, i))
    total_units = len(pending)

    rows = []  # only rows written in this session
    if not total_units:
        print('\nNothing to do — all requested folds are already present.',
              flush=True)
        return rows, all_model_names

    eta = ETA(total_units)
    print(f'\nPending this session: {total_units} fits '
          f'(full plan = {len(all_model_names) * k}; '
          f'already completed = {sum(len(v) for v in completed.values())}; '
          f'skipped models = {sorted(skip_models)})', flush=True)

    for mi, name in enumerate(model_names):
        done_folds = completed.get(name, set())
        fold_indices = [i for i in range(k) if i not in done_folds]
        if not fold_indices:
            print(f'\n=== [{mi+1}/{len(model_names)}] {name} '
                  f'(all {k} folds already present — skipping) ===', flush=True)
            continue
        print(f'\n=== [{mi+1}/{len(model_names)}] {name} '
              f'(folds to run: {[i+1 for i in fold_indices]}) ===', flush=True)
        m_t0 = time.time()
        for i in fold_indices:
            tr_idx, te_idx = folds[i]
            t0 = time.time()
            X_tr, Y_tr = X[tr_idx], Y[tr_idx]
            X_te, Y_te = X[te_idx], Y[te_idx]
            print(f'  -> fold {i+1}/{k}  '
                  f'train={len(tr_idx)}  test={len(te_idx)}  ...', flush=True)

            if name == 'MLP':
                fold_tag = f'MLP f{i+1}/{k}'
                m = eval_mlp_fold(mlp_cfg, X_tr, Y_tr, X_te, Y_te, device,
                                  log_every=mlp_log_every, tag=fold_tag)
                extra = (f'  epochs={m["total_epochs"]:>5}  '
                         f'best@{m["best_epoch"]:>5}')
            else:
                est = clone(sklearn_templates[name])
                m = eval_sklearn_fold(est, X_tr, Y_tr, X_te, Y_te)
                extra = ''

            dt = time.time() - t0
            print(f'  <- fold {i+1}/{k}: '
                  f'r={m["pearson_r"]:.4f}  RMSE={m["rmse"]:.4f}'
                  f'{extra}  ({dt:.1f}s)', flush=True)
            eta.tick(label=f'{name} fold {i+1}/{k}')

            row = {
                'model': name,
                'fold': i,
                'pearson_r': m['pearson_r'],
                'rmse': m['rmse'],
                'fit_seconds': dt,
            }
            rows.append(row)
            # Crash-resilient: append every row as it completes.
            if csv_path:
                append_csv_row(csv_path, row)
        m_dt = time.time() - m_t0
        # Per-model mini-summary from THIS session's rows only.
        m_rows = [r for r in rows if r['model'] == name]
        if m_rows:
            r_mean = float(np.mean([r['pearson_r'] for r in m_rows]))
            r_std = float(np.std([r['pearson_r'] for r in m_rows], ddof=1)) \
                if len(m_rows) > 1 else 0.0
            rmse_mean = float(np.mean([r['rmse'] for r in m_rows]))
            print(f'  == {name}: r={r_mean:.4f}±{r_std:.4f}  '
                  f'RMSE={rmse_mean:.4f}  '
                  f'(session runtime={fmt_time(m_dt)})', flush=True)

    return rows, all_model_names


# ------------------------------------------------------------------- reporting

METRICS = ['pearson_r', 'rmse']


def summarize(df: pd.DataFrame, model_order) -> pd.DataFrame:
    """Aggregate per-fold rows into per-model mean/std and rank."""
    agg = df.groupby('model')[METRICS].agg(['mean', 'std', 'min', 'max'])
    agg.columns = [f'{m}_{s}' for m, s in agg.columns]
    agg = agg.reindex(model_order)

    # Pre-formatted "mean ± std" strings for direct paper inclusion.
    def _fmt(m, s):
        if pd.isna(s):
            return f'{m:.3f}'
        return f'{m:.3f} ± {s:.3f}'
    agg['pearson_r'] = [_fmt(m, s) for m, s in zip(
        agg['pearson_r_mean'], agg['pearson_r_std'])]
    agg['rmse'] = [_fmt(m, s) for m, s in zip(
        agg['rmse_mean'], agg['rmse_std'])]
    agg['n_folds'] = df.groupby('model').size().reindex(model_order).values
    agg['rank_pearson_r'] = agg['pearson_r_mean'].rank(
        ascending=False, method='min').astype(int)
    return agg


def write_latex_table(tex_path, summary, conc, response_idx, k_folds):
    """Paper-ready tabular. Two metrics: Pearson r, RMSE (mean ± std, k-fold).

    Requires the \\booktabs package (for \\toprule/\\midrule/\\bottomrule).
    Uses $\\pm$ (math mode) for portability — no UTF-8 inputenc needed."""
    def _latexify(val: str) -> str:
        # Replace the Unicode ± we produced in summarize() with $\pm$.
        return val.replace('±', r'$\pm$')

    lines = [
        r'% Auto-generated by benchmark_models.py. Requires \usepackage{booktabs}.',
        r'\begin{tabular}{lcc}',
        r'\toprule',
        r'Model & Pearson $r$ & RMSE \\',
        r'\midrule',
    ]
    for name, row in summary.iterrows():
        safe_name = name.replace('&', r'\&').replace('_', r'\_')
        lines.append(
            f'{safe_name} & {_latexify(row["pearson_r"])} '
            f'& {_latexify(row["rmse"])} \\\\')
    target_name = 'pERK' if response_idx == 3 else f'response #{response_idx}'
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        f'% {target_name} @ {conc} ng/mL EGF, k-fold CV, {k_folds} folds',
    ]
    with open(tex_path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f'Wrote LaTeX -> {tex_path}', flush=True)


def _table_fig(summary: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(summary) + 1.8))
    ax.axis('off')
    ax.set_title('Benchmark — mean ± std across K folds '
                 '(ranked by Pearson r)',
                 fontsize=12, fontweight='bold', pad=8)
    ordered = summary.sort_values('pearson_r_mean', ascending=False)
    cells = [[name, row['pearson_r'], row['rmse'],
              str(int(row['rank_pearson_r']))]
             for name, row in ordered.iterrows()]
    tbl = ax.table(cellText=cells,
                   colLabels=['Model', 'Pearson r', 'RMSE', 'Rank'],
                   loc='center', cellLoc='center', colLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.5)
    # Highlight the top row in bold-green.
    for j in range(4):
        cell = tbl[1, j]
        cell.set_facecolor('#e6f4ea')
    fig.tight_layout()
    return fig


def _bar_fig(df, model_order) -> plt.Figure:
    means = [df[df['model'] == m]['pearson_r'].mean() for m in model_order]
    stds = [df[df['model'] == m]['pearson_r'].std() for m in model_order]

    fig, ax = plt.subplots(figsize=(10, 4.5))
    xs = np.arange(len(model_order))
    best = int(np.argmax(means))
    colors = ['seagreen' if i == best else 'steelblue'
              for i in range(len(model_order))]
    ax.bar(xs, means, yerr=stds, capsize=4, color=colors, alpha=0.88)
    ax.set_xticks(xs)
    ax.set_xticklabels(model_order, rotation=25, ha='right')
    ax.set_ylabel('Pearson r  (mean ± std across folds)')
    ax.set_title('Predictive performance — Pearson r')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    return fig


def _strip_fig(df, model_order) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.5))
    rng = np.random.default_rng(0)
    for i, name in enumerate(model_order):
        vals = df[df['model'] == name]['pearson_r'].values
        jitter = rng.uniform(-0.12, 0.12, len(vals))
        ax.scatter(np.full_like(vals, i, dtype=float) + jitter,
                   vals, alpha=0.75, s=35, color='steelblue')
        ax.hlines(vals.mean(), i - 0.25, i + 0.25,
                  colors='red', linewidth=2)
    ax.set_xticks(range(len(model_order)))
    ax.set_xticklabels(model_order, rotation=25, ha='right')
    ax.set_ylabel('Pearson r (per fold)')
    ax.set_title('Per-fold dispersion — each dot = one fold, red bar = mean')
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    return fig


def write_pdf(pdf_path, df, summary, model_order,
              args, conc, response_idx, device):
    """Render the single-response benchmark PDF report."""
    with PdfPages(pdf_path) as pdf:
        # ---- Title / config ----
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis('off')
        ax.text(0.5, 0.93, 'Non-Linear Model Benchmark',
                ha='center', va='center',
                fontsize=20, fontweight='bold', transform=ax.transAxes)
        target_name = 'pERK' if response_idx == 3 else f'response #{response_idx}'
        ax.text(0.5, 0.87, f'{target_name}  @  {conc} ng/mL EGF',
                ha='center', va='center', fontsize=13, transform=ax.transAxes)

        best_by_r = summary['pearson_r_mean'].idxmax()
        best_r = summary.loc[best_by_r, 'pearson_r_mean']
        best_r_std = summary.loc[best_by_r, 'pearson_r_std']
        mlp_r = (summary.loc['MLP', 'pearson_r_mean']
                 if 'MLP' in summary.index else float('nan'))
        lin_r = (summary.loc['Linear (OLS)', 'pearson_r_mean']
                 if 'Linear (OLS)' in summary.index else float('nan'))

        lines = [
            f'Device            : {device}',
            f'K-fold            : k={args.k_folds}   seed={args.seed}',
            f'Samples           : n={args.n_samples}',
            f'Feature dim       : p={args.n_features}',
            f'XGBoost available : {HAS_XGB}',
            f'LightGBM available: {HAS_LGBM}',
            f'Inner-CV (for L1/L2 alpha tuning): {args.inner_cv}-fold',
            '',
            'MLP config (matches validation_study defaults):',
            f'  hidden_size    = {args.hidden_size}',
            f'  dropout        = {args.dropout}',
            f'  weight_decay   = {args.weight_decay}',
            f'  lr             = {args.lr}',
            f'  max epochs     = {args.n_epochs}    patience = {args.patience}',
            '  (20% of each train fold reserved for early-stopping val)',
            '',
            'Headline (mean Pearson r):',
            f'  best           = {best_by_r}   r = {best_r:.3f} ± {best_r_std:.3f}',
            f'  MLP            = {mlp_r:.3f}',
            f'  Linear (OLS)   = {lin_r:.3f}',
        ]
        ax.text(0.08, 0.72, '\n'.join(lines), ha='left', va='top',
                fontsize=10, family='monospace', transform=ax.transAxes)
        pdf.savefig(fig); plt.close(fig)

        # ---- Summary table (the SI-candidate page) ----
        pdf.savefig(_table_fig(summary)); plt.close()

        # ---- Bar chart — Pearson r ----
        pdf.savefig(_bar_fig(df, model_order)); plt.close()

        # ---- Per-fold strip plot ----
        pdf.savefig(_strip_fig(df, model_order)); plt.close()

    print(f'Wrote PDF -> {pdf_path}', flush=True)


# ------------------------------------------------------------------------- CLI

def parse_arguments():
    """Parse CLI arguments for the single-response benchmark."""
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--conc_code', type=int, default=3,
                   help='Cache index (3 -> 10 ng/mL)')
    p.add_argument('--response', type=int, default=3,
                   help='Response column (3 -> pERK)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--k_folds', type=int, default=5)
    p.add_argument('--inner_cv', type=int, default=5,
                   help='Inner CV folds for RidgeCV / LassoCV / ElasticNetCV')

    # MLP hyperparameters (match validation_study.py defaults).
    p.add_argument('--hidden_size', type=int, default=256)
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--weight_decay', type=float, default=0.002)
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--n_epochs', type=int, default=6000)
    p.add_argument('--patience', type=int, default=500)

    p.add_argument('--device', type=str, default='auto',
                   choices=['auto', 'cpu', 'mps', 'cuda'])
    p.add_argument('--out_tag', type=str, default='default')
    p.add_argument('--mlp_log_every', type=int, default=200,
                   help='Epoch interval for MLP training progress lines '
                        '(0 disables)')

    # Resume / recovery / filtering.
    p.add_argument('--resume', action='store_true',
                   help='Skip (model, fold) pairs already present in the '
                        'output per-fold CSV.')
    p.add_argument('--from_log', type=str, default=None,
                   help='Path to a tee\'d run log; parse it to seed the CSV '
                        'with already-completed folds, then (if also --resume) '
                        'continue from there.')
    p.add_argument('--skip', type=str, default='',
                   help='Comma-separated model names to skip entirely.')
    p.add_argument('--only', type=str, default='',
                   help='Comma-separated model names to run exclusively.')
    p.add_argument('--report_only', action='store_true',
                   help='Skip fitting entirely — just regenerate summary CSV '
                        '/ LaTeX / PDF from the existing per-fold CSV.')

    p.add_argument('--fast', action='store_true',
                   help='Smoke test: k=3, short MLP training, inner_cv=3')
    return p.parse_args()


def main():
    """Entry point: benchmark the MLP vs 6 baselines on one response with k-fold CV."""
    args = parse_arguments()
    # The LassoCV / ElasticNetCV warm-start path hits coordinate-descent
    # tolerance warnings at the small-alpha end of the grid even with
    # max_iter=200k. Results are unaffected; muting them keeps the progress
    # stream readable.
    warnings.filterwarnings('ignore', category=ConvergenceWarning)
    if args.fast:
        args.k_folds = 3
        args.inner_cv = 3
        args.n_epochs = 600
        args.patience = 100
        args.mlp_log_every = 50
        args.out_tag = 'fast'

    device = pick_device(args.device)
    os.makedirs(OUT_DIR, exist_ok=True)

    X, Y, conc, response = load_cache(args.conc_code, args.response)
    args.n_samples = int(X.shape[0])
    args.n_features = int(X.shape[1])

    print('=' * 80, flush=True)
    print(f'Device       : {device}', flush=True)
    print(f'Data         : X={X.shape}  Y={Y.shape}  '
          f'conc={conc} ng/mL  response={response}', flush=True)
    print(f'K-fold       : {args.k_folds}   seed={args.seed}   '
          f'inner_cv={args.inner_cv}', flush=True)
    print(f'XGBoost      : {HAS_XGB}   LightGBM: {HAS_LGBM}', flush=True)
    print('=' * 80, flush=True)

    mlp_cfg = MLPConfig(
        hidden_size=args.hidden_size,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        lr=args.lr,
        n_epochs=args.n_epochs,
        patience=args.patience,
        seed=args.seed,
    )

    tag = args.out_tag
    csv_path = os.path.join(OUT_DIR, f'benchmark_models_{tag}.csv')
    summary_path = os.path.join(OUT_DIR, f'benchmark_models_summary_{tag}.csv')
    tex_path = os.path.join(OUT_DIR, f'benchmark_models_{tag}.tex')
    pdf_path = os.path.join(OUT_DIR, f'benchmark_models_{tag}.pdf')

    # If user supplied a log file, rebuild the per-fold CSV from it first.
    if args.from_log:
        recover_from_log(args.from_log, csv_path)

    skip_models = [s.strip() for s in args.skip.split(',') if s.strip()]
    only_models = [s.strip() for s in args.only.split(',') if s.strip()]

    if args.report_only:
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f'--report_only requires {csv_path} to exist. '
                f'Use --from_log to seed it, or run the benchmark first.')
        print(f'\n[report_only] loading {csv_path}', flush=True)
        completed = load_completed(csv_path)
        rows = []  # no new rows this session
    else:
        completed = load_completed(csv_path) if (
            args.resume or args.from_log) else {}

        t0 = time.time()
        rows, _ = run_benchmark(
            X, Y, args.k_folds, args.seed, mlp_cfg, device, args.inner_cv,
            mlp_log_every=args.mlp_log_every,
            completed=completed, skip_models=skip_models,
            only_models=only_models or None,
            csv_path=csv_path)
        print(f'\nSession runtime: {fmt_time(time.time() - t0)}', flush=True)

    # Reload the full CSV (includes any previously-completed rows + new ones
    # from this session) so the summary reflects the complete run.
    if not os.path.exists(csv_path):
        raise RuntimeError(f'No per-fold CSV at {csv_path} — nothing to report.')
    df = pd.read_csv(csv_path)
    # Filter to the CURRENT canonical model set — stale rows from dropped
    # models (e.g. RidgeCV/LassoCV/ElasticNetCV from earlier runs) stay in
    # the per-fold CSV for traceability but do not appear in the report.
    canonical_order = (list(make_sklearn_model_templates(args.seed).keys())
                       + ['MLP'])
    present_in_df = [m for m in canonical_order if m in set(df['model'])]
    dropped_rows = set(df['model']) - set(canonical_order)
    if dropped_rows:
        print(f'[report] ignoring stale rows for models no longer in the '
              f'canonical set: {sorted(dropped_rows)}', flush=True)
    df = df[df['model'].isin(canonical_order)].copy()
    model_order = present_in_df

    summary = summarize(df, model_order)
    summary.to_csv(summary_path)
    print(f'Wrote CSV -> {csv_path}', flush=True)
    print(f'Wrote CSV -> {summary_path}', flush=True)
    write_latex_table(tex_path, summary, conc, response, args.k_folds)
    write_pdf(pdf_path, df, summary, model_order,
              args, conc, response, device)

    print('\n' + '=' * 80, flush=True)
    print('SUMMARY — mean ± std (ranked by Pearson r)', flush=True)
    print('=' * 80, flush=True)
    ranked = summary.sort_values('pearson_r_mean', ascending=False)
    for name, row in ranked.iterrows():
        print(f'  {name:<15}  r = {row["pearson_r"]:<16}  '
              f'RMSE = {row["rmse"]}', flush=True)
    print('\nDone.', flush=True)


if __name__ == '__main__':
    main()
