"""
validation_study.py

Peer-review-grade evaluation of Linear vs 2-layer MLP regressors on a cached
(concentration, response) subset of the screen data.

What it does
------------
  1. K-fold cross-validation with early stopping on a held-out validation split
     (nested inside each training fold so test data never informs stopping).
  2. Architecture ablation — hidden-layer width sweep (bottleneck → wide).
  3. Regularization ablation — weight_decay × dropout grid.
  4. Seed sweep on the best MLP configuration (random init + random split).
  5. Reports Pearson r, R², RMSE, and MAE (mean ± std across folds/seeds).

Outputs
-------
  output/validation_study_<tag>.csv    every per-run row (one fold/seed per row)
  output/validation_study_<tag>.pdf    tables + plots summary report

Usage
-----
  # Full study on cached pERK @ 10 ng/mL (conc_code=3, response=3):
  python validation_study.py

  # Quick smoke test (minutes):
  python validation_study.py --fast

  # Change the target readout or concentration:
  python validation_study.py --conc_code 3 --response 18   # pEGFR @ 10 ng/mL
"""

import argparse
import os
import time
from dataclasses import dataclass, asdict, replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import pearsonr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split

from model import LinearRegression, MLPRegression

CACHE_DIR = 'cache'
OUT_DIR = 'output'


# ---------------------------------------------------------------- utilities --

def fmt_time(s: float) -> str:
    s = max(0, int(s))
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f'{h:d}:{m:02d}:{s:02d}' if h else f'{m:d}:{s:02d}'


def pick_device(pref: str) -> torch.device:
    """Resolve a device preference into a torch.device (auto -> MPS/CUDA/CPU)."""
    if pref == 'cpu':
        return torch.device('cpu')
    if pref in ('mps', 'auto') and torch.backends.mps.is_available():
        return torch.device('mps')
    if pref in ('cuda', 'auto') and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


class ETA:
    """Tiny elapsed-time / ETA tracker for progress logging."""
    def __init__(self, total: int):
        self.total = total
        self.done = 0
        self.t0 = time.time()

    def tick(self):
        self.done += 1
        elapsed = time.time() - self.t0
        avg = elapsed / self.done
        remaining = avg * (self.total - self.done)
        pct = 100.0 * self.done / self.total if self.total else 0
        print(f'  [progress] {self.done}/{self.total} runs ({pct:5.1f}%)  '
              f'elapsed={fmt_time(elapsed)}  eta={fmt_time(remaining)}',
              flush=True)


def load_cache(conc_code: int, response_idx: int):
    """Load a cached (X, Y, concentration, response_idx) tuple."""
    path = os.path.join(CACHE_DIR, f'conc{conc_code}_resp{response_idx}.npz')
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'Missing cache: {path}.\n'
            f'Run:  python prepare_data.py --conc_code {conc_code} '
            f'--response {response_idx}')
    z = np.load(path)
    return z['X'], z['Y'], float(z['concentration']), int(z['response_idx'])


def compute_metrics(y_true, y_pred):
    """Return Pearson r, R^2, RMSE and MAE for predictions."""
    r, _ = pearsonr(y_true, y_pred)
    return {
        'pearson_r': float(r),
        'r2': float(r2_score(y_true, y_pred)),
        'rmse': float(np.sqrt(mean_squared_error(y_true, y_pred))),
        'mae': float(mean_absolute_error(y_true, y_pred)),
    }


# ------------------------------------------------------------------- config --

@dataclass
class RunConfig:
    """One ablation configuration (model type, hidden size, dropout, weight decay, seed)."""
    model_type: str        # 'Linear' | 'MLP'
    hidden_size: int       # ignored for Linear
    dropout: float         # ignored for Linear
    weight_decay: float
    lr: float
    n_epochs: int
    patience: int
    seed: int


def build_model(cfg: RunConfig, input_size: int):
    """Construct the model for a RunConfig (closed-form linear or MLP)."""
    if cfg.model_type == 'Linear':
        return LinearRegression(input_size=input_size)
    return MLPRegression(input_size=input_size,
                         hidden_size=cfg.hidden_size,
                         dropout=cfg.dropout)


# ----------------------------------------------------------------- training --

def train_with_early_stopping(model, X_tr, Y_tr, X_val, Y_val, cfg):
    """Train an MLP with early stopping on a nested validation split."""
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr,
                           weight_decay=cfg.weight_decay)
    model.initialize()

    best_val = float('inf')
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_epoch = 0
    patience_left = cfg.patience
    total_epochs = 0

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

    model.load_state_dict(best_state)
    return best_val, best_epoch, total_epochs


@torch.no_grad()
def predict(model, X):
    """Run a trained model in eval mode; return CPU numpy predictions."""
    model.eval()
    return model(X).detach().cpu().numpy()


def run_single(cfg, X_tr_np, Y_tr_np, X_te_np, Y_te_np, device, val_frac=0.2):
    """Train on X_tr/Y_tr (with nested val for early stopping), evaluate on X_te."""
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    Xs, Xv, Ys, Yv = train_test_split(
        X_tr_np, Y_tr_np, test_size=val_frac, random_state=cfg.seed)

    Xs_t = torch.from_numpy(Xs).to(device)
    Ys_t = torch.from_numpy(Ys).to(device)
    Xv_t = torch.from_numpy(Xv).to(device)
    Yv_t = torch.from_numpy(Yv).to(device)
    Xte_t = torch.from_numpy(X_te_np).to(device)

    model = build_model(cfg, X_tr_np.shape[1]).to(device)
    best_val, best_epoch, total_epochs = train_with_early_stopping(
        model, Xs_t, Ys_t, Xv_t, Yv_t, cfg)

    y_pred = predict(model, Xte_t)
    metrics = compute_metrics(Y_te_np, y_pred)
    metrics.update({
        'best_val_loss': best_val,
        'best_epoch': best_epoch,
        'total_epochs': total_epochs,
    })
    return metrics


def run_kfold(cfg: RunConfig, X, Y, device, k: int, eta: ETA, tag: str):
    """Run k-fold CV for one model configuration; return per-fold metrics."""
    kf = KFold(n_splits=k, shuffle=True, random_state=cfg.seed)
    rows = []
    for i, (tr_idx, te_idx) in enumerate(kf.split(X)):
        t0 = time.time()
        m = run_single(cfg, X[tr_idx], Y[tr_idx], X[te_idx], Y[te_idx], device)
        dt = time.time() - t0
        print(f'  [{tag}] fold {i+1}/{k}: r={m["pearson_r"]:.4f}  '
              f'R²={m["r2"]:.4f}  RMSE={m["rmse"]:.4f}  MAE={m["mae"]:.4f}  '
              f'epochs={m["total_epochs"]:>5}  best@{m["best_epoch"]:>5}  '
              f'{dt:.1f}s', flush=True)
        rows.append({'fold': i, **m})
        eta.tick()
    return rows


# ---------------------------------------------------------- experiment runners

def exp_linear_baseline(X, Y, base, k, device, eta):
    """Ablation: 5-fold closed-form RidgeCV linear baseline."""
    # Use closed-form ridge regression (RidgeCV) for the linear baseline.
    # The previous Adam-trained nn.Linear under-fit at lr=2e-4 (never triggered
    # early stopping in 6000 epochs) and produced an artificially weak
    # baseline (Pearson r ~ 0.54, R^2 < 0). Closed-form ridge is the standard
    # least-squares reference and does not depend on an optimizer schedule.
    print(f'\n=== Linear baseline — RidgeCV (K-fold, k={k}) ===', flush=True)
    alphas = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
    kf = KFold(n_splits=k, shuffle=True, random_state=base.seed)
    rows = []
    for i, (tr_idx, te_idx) in enumerate(kf.split(X)):
        t0 = time.time()
        mdl = RidgeCV(alphas=alphas)
        mdl.fit(X[tr_idx], Y[tr_idx])
        yp = mdl.predict(X[te_idx])
        r, _ = pearsonr(Y[te_idx], yp)
        m = {
            'pearson_r':     float(r),
            'r2':            float(r2_score(Y[te_idx], yp)),
            'rmse':          float(np.sqrt(mean_squared_error(Y[te_idx], yp))),
            'mae':           float(mean_absolute_error(Y[te_idx], yp)),
            'best_val_loss': float('nan'),
            'best_epoch':    0,
            'total_epochs':  0,
        }
        dt = time.time() - t0
        print(f'  [Linear   ] fold {i+1}/{k}: r={m["pearson_r"]:.4f}  '
              f'R²={m["r2"]:.4f}  RMSE={m["rmse"]:.4f}  MAE={m["mae"]:.4f}  '
              f'alpha={mdl.alpha_:g}  {dt:.1f}s', flush=True)
        rows.append({
            'fold': i,
            **m,
            'experiment': 'linear_baseline',
            'model_type': 'Linear',
            'hidden_size': None,
            'dropout': None,
            'weight_decay': float(mdl.alpha_),
            'seed_param': base.seed,
        })
        eta.tick()
    return rows


def exp_mlp_default(X, Y, base, k, device, eta):
    """Ablation: the default MLP configuration across folds."""
    cfg = replace(base, model_type='MLP')
    print(f'\n=== MLP default baseline (K-fold, k={k}) ===', flush=True)
    rows = run_kfold(cfg, X, Y, device, k, eta, 'MLP-def  ')
    for r in rows:
        r.update({
            'experiment': 'mlp_baseline',
            'model_type': 'MLP',
            'hidden_size': cfg.hidden_size,
            'dropout': cfg.dropout,
            'weight_decay': cfg.weight_decay,
            'seed_param': cfg.seed,
        })
    return rows


def exp_arch(X, Y, base, hidden_sizes, k, device, eta):
    """Ablation: sweep the hidden-layer size."""
    print(f'\n=== Architecture ablation (hidden_sizes={hidden_sizes}, k={k}) ===',
          flush=True)
    rows = []
    for h in hidden_sizes:
        cfg = replace(base, model_type='MLP', hidden_size=h)
        print(f'\n--- hidden_size={h} ---', flush=True)
        fold_rows = run_kfold(cfg, X, Y, device, k, eta, f'arch h={h:>4}')
        for r in fold_rows:
            r.update({
                'experiment': 'arch_ablation',
                'model_type': 'MLP',
                'hidden_size': h,
                'dropout': cfg.dropout,
                'weight_decay': cfg.weight_decay,
                'seed_param': cfg.seed,
            })
            rows.append(r)
    return rows


def exp_reg(X, Y, base, weight_decays, dropouts, k, device, eta):
    """Ablation: sweep dropout x weight-decay regularisation."""
    print(f'\n=== Regularization ablation '
          f'(wd={weight_decays}, dropout={dropouts}, k={k}) ===', flush=True)
    rows = []
    for wd in weight_decays:
        for dr in dropouts:
            cfg = replace(base, model_type='MLP', weight_decay=wd, dropout=dr)
            print(f'\n--- wd={wd}, dropout={dr} ---', flush=True)
            tag = f'reg wd={wd} dr={dr}'
            fold_rows = run_kfold(cfg, X, Y, device, k, eta, tag)
            for r in fold_rows:
                r.update({
                    'experiment': 'reg_ablation',
                    'model_type': 'MLP',
                    'hidden_size': cfg.hidden_size,
                    'dropout': dr,
                    'weight_decay': wd,
                    'seed_param': cfg.seed,
                })
                rows.append(r)
    return rows


def exp_seed_sweep(X, Y, best_cfg, seeds, device, eta, test_frac=0.2):
    """Ablation: repeat the best MLP across random seeds."""
    print(f'\n=== Seed sweep — best MLP config across {len(seeds)} seeds ===',
          flush=True)
    print(f'  best: hidden_size={best_cfg.hidden_size}  '
          f'dropout={best_cfg.dropout}  weight_decay={best_cfg.weight_decay}',
          flush=True)
    rows = []
    for i, seed in enumerate(seeds):
        cfg = replace(best_cfg, seed=seed)
        X_tr, X_te, Y_tr, Y_te = train_test_split(
            X, Y, test_size=test_frac, random_state=seed)
        t0 = time.time()
        m = run_single(cfg, X_tr, Y_tr, X_te, Y_te, device)
        dt = time.time() - t0
        print(f'  [seed] {i+1}/{len(seeds)} seed={seed:>3}: '
              f'r={m["pearson_r"]:.4f}  R²={m["r2"]:.4f}  '
              f'RMSE={m["rmse"]:.4f}  MAE={m["mae"]:.4f}  '
              f'epochs={m["total_epochs"]:>5}  best@{m["best_epoch"]:>5}  '
              f'{dt:.1f}s', flush=True)
        rows.append({
            'experiment': 'seed_sweep',
            'model_type': 'MLP',
            'hidden_size': cfg.hidden_size,
            'dropout': cfg.dropout,
            'weight_decay': cfg.weight_decay,
            'seed_param': seed,
            'fold': -1,
            **m,
        })
        eta.tick()
    return rows


# ---------------------------------------------------------------- reporting --

def pick_best_mlp(df: pd.DataFrame):
    """Select the best-performing MLP configuration from the ablation results."""
    mlp = df[df['model_type'] == 'MLP'].copy()
    grp = mlp.groupby(['hidden_size', 'dropout', 'weight_decay'])['pearson_r'].mean()
    best_key = grp.idxmax()
    return {
        'hidden_size': int(best_key[0]),
        'dropout': float(best_key[1]),
        'weight_decay': float(best_key[2]),
        'mean_pearson_r': float(grp.loc[best_key]),
    }


def _fig_from_dataframe(title: str, df_summary: pd.DataFrame,
                        figsize=(12, 4), float_fmt='{:.4f}'):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis('off')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=8)

    if isinstance(df_summary.index, pd.MultiIndex):
        idx_names = list(df_summary.index.names)
    else:
        idx_names = [df_summary.index.name or 'index']

    col_labels = idx_names + [
        '.'.join(str(x) for x in c) if isinstance(c, tuple) else str(c)
        for c in df_summary.columns
    ]

    cell_rows = []
    for idx, row in df_summary.iterrows():
        idx_cells = list(idx) if isinstance(idx, tuple) else [idx]
        idx_cells = [str(x) for x in idx_cells]
        value_cells = [
            float_fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
            for v in row.values
        ]
        cell_rows.append(idx_cells + value_cells)

    tbl = ax.table(cellText=cell_rows, colLabels=col_labels,
                   loc='center', cellLoc='center', colLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1, 1.35)
    fig.tight_layout()
    return fig


def write_pdf(pdf_path: str, df: pd.DataFrame, best_info: dict,
              args, conc: float, response_idx: int):
    """Render the validation-study PDF (tables, ablation heatmaps, seed distribution)."""
    metrics = ['pearson_r', 'r2', 'rmse', 'mae']

    with PdfPages(pdf_path) as pdf:
        # ------- Title page -------
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis('off')
        ax.text(0.5, 0.92, 'Validation Study',
                ha='center', va='center', fontsize=20, fontweight='bold',
                transform=ax.transAxes)
        ax.text(0.5, 0.86, f'response #{response_idx}  @  {conc} ng/mL EGF',
                ha='center', va='center', fontsize=13,
                transform=ax.transAxes)
        ax.text(0.5, 0.82, 'Linear vs 2-layer MLP regressors — peer-review checks',
                ha='center', va='center', fontsize=11, style='italic',
                transform=ax.transAxes)
        lines = [
            f'Base seed         : {args.seed}',
            f'Max epochs        : {args.n_epochs}',
            f'Early-stop patience: {args.patience}  (on nested val loss)',
            f'K-fold CV         : k={args.k_folds}',
            f'Hidden sizes      : {args.hidden_sizes}',
            f'Weight decays     : {args.weight_decays}',
            f'Dropouts          : {args.dropouts}',
            f'Seed sweep seeds  : {args.seeds}',
            f'Device            : {args.device}',
            '',
            'Best MLP config (by mean Pearson r across all runs):',
            f'  hidden_size  = {best_info["hidden_size"]}',
            f'  dropout      = {best_info["dropout"]}',
            f'  weight_decay = {best_info["weight_decay"]}',
            f'  mean r       = {best_info["mean_pearson_r"]:.4f}',
        ]
        ax.text(0.08, 0.72, '\n'.join(lines), ha='left', va='top',
                fontsize=10, family='monospace', transform=ax.transAxes)
        pdf.savefig(fig)
        plt.close(fig)

        # ------- Baselines -------
        base_df = df[df['experiment'].isin(['linear_baseline', 'mlp_baseline'])]
        if len(base_df):
            summ = base_df.groupby(['experiment', 'model_type'])[metrics] \
                          .agg(['mean', 'std'])
            fig = _fig_from_dataframe(
                'Baselines — K-fold CV (mean ± std across folds)',
                summ, figsize=(12, 3.2))
            pdf.savefig(fig)
            plt.close(fig)

        # ------- Architecture ablation -------
        arch_df = df[df['experiment'] == 'arch_ablation']
        if len(arch_df):
            summ = arch_df.groupby('hidden_size')[metrics].agg(['mean', 'std'])
            fig = _fig_from_dataframe(
                'Architecture ablation — K-fold CV (mean ± std)',
                summ, figsize=(12, 4.2))
            pdf.savefig(fig)
            plt.close(fig)

            fig, ax = plt.subplots(figsize=(10, 5))
            hs = sorted(arch_df['hidden_size'].unique())
            means = [arch_df[arch_df['hidden_size'] == h]['pearson_r'].mean()
                     for h in hs]
            stds = [arch_df[arch_df['hidden_size'] == h]['pearson_r'].std()
                    for h in hs]
            ax.bar(range(len(hs)), means, yerr=stds, capsize=5, alpha=0.8,
                   color='steelblue')
            ax.set_xticks(range(len(hs)))
            ax.set_xticklabels([str(h) for h in hs])
            ax.set_xlabel('Hidden layer size')
            ax.set_ylabel('Pearson r  (mean ± std)')
            ax.set_title('Architecture ablation — Pearson r across K folds')
            ax.grid(axis='y', alpha=0.3)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # ------- Regularization ablation -------
        reg_df = df[df['experiment'] == 'reg_ablation']
        if len(reg_df):
            summ = reg_df.groupby(['weight_decay', 'dropout'])[metrics] \
                         .agg(['mean', 'std'])
            fig = _fig_from_dataframe(
                'Regularization ablation — K-fold CV (mean ± std)',
                summ, figsize=(13, 5))
            pdf.savefig(fig)
            plt.close(fig)

            # Heatmap
            pivot = reg_df.groupby(['weight_decay', 'dropout'])['pearson_r'] \
                          .mean().unstack()
            fig, ax = plt.subplots(figsize=(8, 5))
            im = ax.imshow(pivot.values, aspect='auto', cmap='viridis')
            ax.set_xticks(range(len(pivot.columns)))
            ax.set_xticklabels([str(c) for c in pivot.columns])
            ax.set_yticks(range(len(pivot.index)))
            ax.set_yticklabels([str(i) for i in pivot.index])
            ax.set_xlabel('Dropout')
            ax.set_ylabel('Weight decay')
            ax.set_title('Regularization grid — mean Pearson r')
            mid = float(pivot.values.mean())
            for i in range(len(pivot.index)):
                for j in range(len(pivot.columns)):
                    v = pivot.values[i, j]
                    ax.text(j, i, f'{v:.3f}', ha='center', va='center',
                            color='white' if v < mid else 'black',
                            fontsize=10)
            fig.colorbar(im, ax=ax)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

        # ------- Seed sweep -------
        seed_df = df[df['experiment'] == 'seed_sweep']
        if len(seed_df):
            summ = seed_df[metrics].agg(['mean', 'std', 'min', 'max']).T
            # summ.index = metrics, summ.columns = stats -> rotate to rows=metrics
            fig, ax = plt.subplots(figsize=(10, 3.2))
            ax.axis('off')
            ax.set_title(
                f'Seed sweep — best MLP config across {len(seed_df)} seeds',
                fontsize=13, fontweight='bold', pad=8)
            rows = [[str(m)] + [f'{summ.loc[m, s]:.4f}' for s in summ.columns]
                    for m in summ.index]
            tbl = ax.table(cellText=rows,
                           colLabels=['metric'] + list(summ.columns),
                           loc='center', cellLoc='center')
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(10)
            tbl.scale(1, 1.5)
            pdf.savefig(fig)
            plt.close(fig)

            # Strip plot across seeds
            fig, axes = plt.subplots(1, 4, figsize=(14, 4))
            rng = np.random.default_rng(0)
            for ax, metric in zip(axes, metrics):
                vals = seed_df[metric].values.astype(float)
                jitter = rng.uniform(-0.08, 0.08, len(vals))
                ax.scatter(jitter, vals, alpha=0.75, s=40, color='steelblue')
                m, s = float(vals.mean()), float(vals.std())
                ax.axhline(m, color='red', ls='--', alpha=0.7,
                           label=f'mean={m:.4f}')
                ax.axhline(m + s, color='orange', ls=':', alpha=0.5)
                ax.axhline(m - s, color='orange', ls=':', alpha=0.5)
                ax.set_xticks([])
                ax.set_xlim(-0.4, 0.4)
                ax.set_title(f'{metric}\n(std={s:.4f})')
                ax.legend(fontsize=8, loc='best')
                ax.grid(axis='y', alpha=0.3)
            fig.suptitle('Seed sweep distribution', fontsize=12)
            fig.tight_layout()
            pdf.savefig(fig)
            plt.close(fig)

    print(f'Wrote PDF -> {pdf_path}', flush=True)


# ------------------------------------------------------------------- main ----

def parse_list(s, caster=float):
    return [caster(x.strip()) for x in s.split(',') if x.strip()]


def parse_arguments():
    """Parse CLI arguments for the validation study."""
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--conc_code', type=int, default=3,
                   help='Index into datanum (3 -> 10 ng/mL)')
    p.add_argument('--response', type=int, default=3,
                   help='Response column (1-indexed; 3 -> pERK)')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--k_folds', type=int, default=5)
    p.add_argument('--n_epochs', type=int, default=6000)
    p.add_argument('--patience', type=int, default=500)
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--hidden_size', type=int, default=256,
                   help='Default hidden size (used for reg ablation)')
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--weight_decay', type=float, default=0.002)
    p.add_argument('--hidden_sizes', type=str, default='32,128,256,512,1024')
    p.add_argument('--weight_decays', type=str, default='0,0.002')
    p.add_argument('--dropouts', type=str, default='0,0.25,0.5')
    p.add_argument('--seeds', type=str, default='42,0,1,2,3,4,5,6,7,8')
    p.add_argument('--device', type=str, default='auto',
                   choices=['auto', 'cpu', 'mps', 'cuda'])
    p.add_argument('--out_tag', type=str, default='default')
    p.add_argument('--fast', action='store_true',
                   help='Small grids + few epochs for smoke-testing')
    return p.parse_args()


def main():
    """Entry point: ablate MLP architecture/regularisation/seed and write the robustness study."""
    args = parse_arguments()
    if args.fast:
        args.n_epochs = 400
        args.patience = 80
        args.k_folds = 3
        args.hidden_sizes = '64,256'
        args.weight_decays = '0,0.002'
        args.dropouts = '0,0.5'
        args.seeds = '42,0,1'
        args.out_tag = 'fast'

    device = pick_device(args.device)
    os.makedirs(OUT_DIR, exist_ok=True)

    X, Y, conc, response = load_cache(args.conc_code, args.response)

    hidden_sizes = parse_list(args.hidden_sizes, int)
    weight_decays = parse_list(args.weight_decays, float)
    dropouts = parse_list(args.dropouts, float)
    seeds = parse_list(args.seeds, int)

    print('=' * 80, flush=True)
    print(f'Device       : {device}', flush=True)
    print(f'Data         : X={X.shape}  Y={Y.shape}  '
          f'conc={conc} ng/mL  response={response}', flush=True)
    print(f'Base seed    : {args.seed}', flush=True)
    print(f'K-fold       : {args.k_folds}', flush=True)
    print(f'Max epochs   : {args.n_epochs}   early-stop patience={args.patience}', flush=True)
    print(f'Hidden sizes : {hidden_sizes}', flush=True)
    print(f'Weight decays: {weight_decays}', flush=True)
    print(f'Dropouts     : {dropouts}', flush=True)
    print(f'Seeds        : {seeds}', flush=True)

    total_runs = (args.k_folds                                         # linear baseline
                  + args.k_folds                                       # mlp baseline
                  + len(hidden_sizes) * args.k_folds                   # arch
                  + len(weight_decays) * len(dropouts) * args.k_folds  # reg
                  + len(seeds))                                        # seed sweep
    print(f'Planned runs : {total_runs}', flush=True)
    print('=' * 80 + '\n', flush=True)
    eta = ETA(total_runs)

    base_cfg = RunConfig(
        model_type='MLP',
        hidden_size=args.hidden_size,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        lr=args.lr,
        n_epochs=args.n_epochs,
        patience=args.patience,
        seed=args.seed,
    )

    rows = []
    rows += exp_linear_baseline(X, Y, base_cfg, args.k_folds, device, eta)
    rows += exp_mlp_default(X, Y, base_cfg, args.k_folds, device, eta)
    rows += exp_arch(X, Y, base_cfg, hidden_sizes, args.k_folds, device, eta)
    rows += exp_reg(X, Y, base_cfg, weight_decays, dropouts,
                    args.k_folds, device, eta)

    df_partial = pd.DataFrame(rows)
    best_info = pick_best_mlp(df_partial)

    best_cfg = replace(base_cfg,
                       model_type='MLP',
                       hidden_size=best_info['hidden_size'],
                       dropout=best_info['dropout'],
                       weight_decay=best_info['weight_decay'])
    rows += exp_seed_sweep(X, Y, best_cfg, seeds, device, eta)

    df = pd.DataFrame(rows)

    tag = args.out_tag
    csv_path = os.path.join(OUT_DIR, f'validation_study_{tag}.csv')
    pdf_path = os.path.join(OUT_DIR, f'validation_study_{tag}.pdf')
    df.to_csv(csv_path, index=False)
    print(f'\nWrote CSV -> {csv_path}', flush=True)
    write_pdf(pdf_path, df, best_info, args, conc, response)

    print('\n' + '=' * 80, flush=True)
    print('SUMMARY — mean ± std across folds/seeds', flush=True)
    print('=' * 80, flush=True)
    for exp_name in ['linear_baseline', 'mlp_baseline',
                     'arch_ablation', 'reg_ablation', 'seed_sweep']:
        sub = df[df['experiment'] == exp_name]
        if len(sub) == 0:
            continue
        print(f'\n[{exp_name}]  n={len(sub)}', flush=True)
        for metric in ['pearson_r', 'r2', 'rmse', 'mae']:
            print(f'  {metric:10s}: {sub[metric].mean():.4f} '
                  f'± {sub[metric].std():.4f}', flush=True)
    print('\nDone.', flush=True)


if __name__ == '__main__':
    main()
