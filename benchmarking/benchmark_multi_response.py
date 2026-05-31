"""
benchmark_multi_response.py

Comprehensive 12-response × 7-model benchmark at a single EGF
concentration (default 1 ng/mL). Select concentration via --conc_code;
outputs are tagged with the concentration so multiple runs coexist.

Responses (index → name, as documented in multi-mlp_jerry.py:55):
    3   pERK
    18  pEGFR
    33  pAKT
    48  pFAK
    63  FoxO3a
    78  pS6
    93  FoxO1
    108 pMTOR
    123 pRSK
    153 pGSK3B
    168 pMEK
    183 pPI3K

Models (identical to benchmark_models.py):
    Linear (OLS), KNN (k=20), SVR (RBF) or KernelRidge (RBF-Nystroem-GPU),
    RandomForest, HistGradientBoosting, LightGBM (if installed),
    MLP (2-layer)

Methodology
-----------
  K-fold CV on each response independently, fresh fold splits per response.
  sklearn models fit directly on each train fold; the MLP trains with early
  stopping on a nested 20% validation split (identical to validation_study).

Resume-safe
-----------
  Every fold writes one row to output/benchmark_multi_response.csv as it
  completes. Re-running with --resume skips (response, model, fold) triples
  already in the CSV, so a crash loses at most the in-flight fold.

Outputs
-------
  output/benchmark_multi_response.csv
      Long-format per-fold rows: response, response_name, model, fold,
      pearson_r, rmse, fit_seconds.
  output/benchmark_multi_response_pearson_r.csv
      Wide pivot: rows = models, cols = responses, cells = "mean ± std".
  output/benchmark_multi_response_rmse.csv
      Same layout, RMSE.
  output/benchmark_multi_response.tex
      LaTeX tabular (Pearson r), paste-ready.
  output/benchmark_multi_response.pdf
      Compact multi-page report: config, Pearson r table, RMSE table,
      Pearson r heatmap, per-response ranking strip.

Usage
-----
  python benchmark_multi_response.py                          # 1 ng/mL (default)
  python benchmark_multi_response.py --conc_code 3            # 10 ng/mL
  python benchmark_multi_response.py --gpu --conc_code 3      # GPU, 10 ng/mL
  python benchmark_multi_response.py --resume                 # pick up after crash
  python benchmark_multi_response.py --skip "SVR (RBF)"       # skip slow models
"""

import argparse
import csv
import os
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold

# Reuse the exact estimators and MLP training recipe used in
# benchmark_models.py — so this comprehensive sweep cannot drift.
from benchmark_models import (
    ETA,
    MLPConfig,
    append_csv_row,
    eval_mlp_fold,
    eval_sklearn_fold,
    fmt_time,
    make_sklearn_model_templates,
    pick_device,
)
import prepare_data as pd_mod

OUT_DIR = 'output'
CACHE_DIR = 'cache'


def conc_tag(conc_code):
    """Derive the concentration-based output tag used in filenames + titles.
    E.g. conc_code=1 → '1ngml', conc_code=3 → '10ngml', conc_code=2 → '6.25ngml'.
    """
    return f'{pd_mod.CONCENTRATION[conc_code]:g}ngml'
RESPONSES = [
    # (response_idx, readable_name) — order matches the pathway grouping
    # requested for the figure/table axis:
    #   ERK cascade (pRSK, pGSK3B, pERK, pMEK), AKT/S6, PI3K,
    #   FoxO1, mTOR, receptor (pEGFR), cytoskeleton (pFAK), FoxO3a.
    (123, 'pRSK'),
    (153, 'pGSK3B'),
    (3,   'pERK'),
    (33,  'pAKT'),
    (78,  'pS6'),
    (183, 'pPI3K'),
    (168, 'pMEK'),
    (93,  'FoxO1'),
    (108, 'pMTOR'),
    (18,  'pEGFR'),
    (48,  'pFAK'),
    (63,  'FoxO3a'),
]

MULTI_CSV_FIELDS = [
    'response', 'response_name', 'model', 'fold',
    'pearson_r', 'rmse', 'fit_seconds',
]


# -------------------------------------------------- cache preprocessing -----

def prepare_caches(conc_code, response_specs):
    """Ensure cache/conc{c}_resp{r}.npz exists for each requested response.
    Data_1.mat is opened exactly once, even when multiple caches are missing.
    """
    missing = [r for (r, _) in response_specs
               if not os.path.exists(pd_mod.cache_path(conc_code, r))]
    if not missing:
        print(f'[cache] all {len(response_specs)} caches already present '
              f'for conc_code={conc_code}', flush=True)
        return

    print(f'[cache] missing {len(missing)} caches for conc_code={conc_code}: '
          f'{missing} — loading Data_1.mat once', flush=True)
    t0 = time.time()
    linear_index, log_response, features = pd_mod.load_raw()
    print(f'[cache] raw loaded in {time.time() - t0:.1f}s — '
          f'features={features.shape}  log_response={log_response.shape}',
          flush=True)

    for r in missing:
        X, Y, wells = pd_mod.extract(conc_code, r,
                                     linear_index, log_response, features)
        pd_mod.save(conc_code, r, X, Y, wells)


def load_cache(conc_code, response_idx):
    """Load a cached (X, Y, concentration, response_idx) tuple for one marker."""
    path = pd_mod.cache_path(conc_code, response_idx)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f'Missing cache: {path}. prepare_caches() should have written it.')
    z = np.load(path)
    return (z['X'], z['Y'],
            float(z['concentration']), int(z['response_idx']))


# ------------------------------------------------------- resume support -----

def load_completed_multi(csv_path):
    """Return dict[(response_idx, model_name)] -> set of completed fold idx."""
    if not csv_path or not os.path.exists(csv_path):
        return {}
    df = pd.read_csv(csv_path)
    out = {}
    for (r, m), grp in df.groupby(['response', 'model']):
        out[(int(r), str(m))] = set(int(f) for f in grp['fold'])
    return out


def append_multi_row(csv_path, row):
    """Append one row with the multi-response schema."""
    new_file = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=MULTI_CSV_FIELDS)
        if new_file:
            w.writeheader()
        w.writerow({k: row.get(k, '') for k in MULTI_CSV_FIELDS})


# --------------------------------------------------------- benchmark loop ---

def _gpu_device(args, device):
    """Return the torch device the sklearn-family GPU shims should use, or
    None if the user didn't opt in or the selected device is CPU."""
    if not args.gpu:
        return None
    if device.type == 'cpu':
        print('[warn] --gpu requested but device is CPU — no GPU acceleration',
              flush=True)
        return None
    return device


def run_multi_response_benchmark(args, device, csv_path, conc_code):
    """Run the k-fold benchmark across all 12 markers; append rows to the results CSV."""
    mlp_cfg = MLPConfig(
        hidden_size=args.hidden_size,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        lr=args.lr,
        n_epochs=args.n_epochs,
        patience=args.patience,
        seed=args.seed,
    )

    gpu_dev = _gpu_device(args, device)
    sklearn_templates = make_sklearn_model_templates(
        args.seed, gpu_device=gpu_dev)
    all_models = list(sklearn_templates.keys()) + ['MLP']

    # Apply CLI skip / only filters.
    skip = set(s.strip() for s in args.skip.split(',') if s.strip())
    only = set(s.strip() for s in args.only.split(',') if s.strip())
    if only:
        unknown = only - set(all_models)
        if unknown:
            print(f'[warn] --only includes unknown models (ignored): {unknown}',
                  flush=True)
        models = [m for m in all_models if m in only]
    else:
        models = [m for m in all_models if m not in skip]

    completed = load_completed_multi(csv_path) if args.resume else {}

    total_units = 0
    for rid, _ in RESPONSES:
        for m in models:
            done_folds = completed.get((rid, m), set())
            total_units += args.k_folds - len(done_folds)

    print(f'\nPlan: {len(RESPONSES)} responses × {len(models)} models × '
          f'{args.k_folds} folds = {len(RESPONSES) * len(models) * args.k_folds} fits',
          flush=True)
    print(f'Already done (from CSV): '
          f'{sum(len(v) for v in completed.values())}', flush=True)
    print(f'Pending this session:    {total_units}', flush=True)
    if total_units == 0:
        print('Nothing to do — all folds already present.', flush=True)
        return

    eta = ETA(total_units)

    for r_pos, (rid, rname) in enumerate(RESPONSES):
        X, Y, conc, _ = load_cache(conc_code, rid)
        print(f'\n{"#"*80}', flush=True)
        print(f'# RESPONSE {r_pos+1}/{len(RESPONSES)}: '
              f'{rname}  (idx={rid})  @  {conc} ng/mL EGF   '
              f'X={X.shape}  Y={Y.shape}', flush=True)
        print('#' * 80, flush=True)

        kf = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)
        folds = list(kf.split(X))

        for mi, name in enumerate(models):
            done_folds = completed.get((rid, name), set())
            fold_indices = [i for i in range(args.k_folds)
                            if i not in done_folds]
            if not fold_indices:
                print(f'  [{rname}/{name}] all {args.k_folds} folds already '
                      f'present — skipping', flush=True)
                continue
            print(f'\n  === [{rname}] [{mi+1}/{len(models)}] {name}  '
                  f'(folds to run: {[i+1 for i in fold_indices]}) ===',
                  flush=True)
            for i in fold_indices:
                tr_idx, te_idx = folds[i]
                X_tr, Y_tr = X[tr_idx], Y[tr_idx]
                X_te, Y_te = X[te_idx], Y[te_idx]
                t0 = time.time()
                if name == 'MLP':
                    fold_tag = f'{rname} MLP f{i+1}/{args.k_folds}'
                    m = eval_mlp_fold(
                        mlp_cfg, X_tr, Y_tr, X_te, Y_te, device,
                        log_every=args.mlp_log_every, tag=fold_tag)
                    extra = f'  epochs={m["total_epochs"]}  best@{m["best_epoch"]}'
                else:
                    est = clone(sklearn_templates[name])
                    m = eval_sklearn_fold(est, X_tr, Y_tr, X_te, Y_te)
                    extra = ''
                dt = time.time() - t0
                print(f'    <- fold {i+1}/{args.k_folds}: '
                      f'r={m["pearson_r"]:.4f}  RMSE={m["rmse"]:.4f}'
                      f'{extra}  ({dt:.1f}s)', flush=True)
                eta.tick(label=f'{rname}/{name} f{i+1}/{args.k_folds}')

                append_multi_row(csv_path, {
                    'response': rid,
                    'response_name': rname,
                    'model': name,
                    'fold': i,
                    'pearson_r': m['pearson_r'],
                    'rmse': m['rmse'],
                    'fit_seconds': dt,
                })


# --------------------------------------------------------- reporting -------

# All model names that have EVER been in the canonical set across CPU and
# GPU configurations. Reports filter the per-fold CSV to this union, so
# stale rows from previous CSV layouts (e.g. RidgeCV/LassoCV/ElasticNetCV)
# stay out. The active set for the current run is derived from the templates
# returned by make_sklearn_model_templates(gpu_device=...), so switching
# --gpu automatically swaps SVR ↔ KernelRidge in both the benchmark and the
# report.
CANONICAL_MODELS = [
    'Linear (OLS)',
    'KNN (k=20)',
    'SVR (RBF)',
    'KernelRidge (RBF-Nystroem-GPU)',
    'RandomForest',
    'HistGradientBoosting',
    'LightGBM',
    'MLP',
]


def build_wide_tables(csv_path):
    """Return two DataFrames (rows=models, cols=response_names) of
    pre-formatted 'mean ± std' strings, one for Pearson r, one for RMSE, and
    also the raw numeric pivot for heatmap/plot use."""
    df = pd.read_csv(csv_path)
    # Keep only the models we're reporting on (in case stale rows exist).
    df = df[df['model'].isin(CANONICAL_MODELS)].copy()

    grp = df.groupby(['model', 'response_name']).agg(
        r_mean=('pearson_r', 'mean'),
        r_std=('pearson_r', 'std'),
        rmse_mean=('rmse', 'mean'),
        rmse_std=('rmse', 'std'),
    ).reset_index()

    model_order = [m for m in CANONICAL_MODELS if m in grp['model'].unique()]
    response_order = [name for (_, name) in RESPONSES
                      if name in grp['response_name'].unique()]

    def _fmt(m, s):
        return f'{m:.3f}' if pd.isna(s) else f'{m:.3f} ± {s:.3f}'

    grp['r_str'] = [_fmt(m, s) for m, s in zip(grp['r_mean'], grp['r_std'])]
    grp['rmse_str'] = [_fmt(m, s) for m, s in zip(grp['rmse_mean'],
                                                  grp['rmse_std'])]

    r_wide = grp.pivot(index='model', columns='response_name', values='r_str') \
                .reindex(index=model_order, columns=response_order)
    rmse_wide = grp.pivot(index='model', columns='response_name',
                          values='rmse_str') \
                   .reindex(index=model_order, columns=response_order)
    r_numeric = grp.pivot(index='model', columns='response_name',
                          values='r_mean') \
                   .reindex(index=model_order, columns=response_order)

    # Per-row "across-responses mean" column (mean of means) — gives a
    # quick-scan answer to "who wins on average".
    r_wide['mean'] = [f'{r_numeric.loc[m].mean():.3f}' for m in model_order]
    rmse_wide['mean'] = [f'{grp[grp.model==m].rmse_mean.mean():.3f}'
                         for m in model_order]

    return r_wide, rmse_wide, r_numeric, model_order, response_order


def write_latex(tex_path, r_wide, response_order, conc):
    """Paper-ready LaTeX tabular of Pearson r per response."""
    cols = response_order + ['mean']
    n = len(cols)
    lines = [
        r'% Auto-generated by benchmark_multi_response.py. Requires \usepackage{booktabs}.',
        r'\begin{tabular}{l' + 'c' * n + '}',
        r'\toprule',
        'Model & ' + ' & '.join(cols) + r' \\',
        r'\midrule',
    ]
    for m in r_wide.index:
        safe = str(m).replace('&', r'\&').replace('_', r'\_')
        cells = [r_wide.loc[m, c].replace('±', r'$\pm$') for c in cols]
        lines.append(f'{safe} & ' + ' & '.join(cells) + r' \\')
    lines += [
        r'\bottomrule',
        r'\end{tabular}',
        '% Pearson r (mean $\\pm$ std, 5-fold CV) across '
        f'{len(response_order)} responses @ {conc:g} ng/mL EGF',
    ]
    with open(tex_path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print(f'Wrote LaTeX -> {tex_path}', flush=True)


def _table_fig(wide_df, title, highlight_row='MLP'):
    fig, ax = plt.subplots(figsize=(2.0 + 1.2 * len(wide_df.columns),
                                    0.55 * len(wide_df) + 1.8))
    ax.axis('off')
    ax.set_title(title, fontsize=12, fontweight='bold', pad=8)
    col_labels = ['Model'] + list(wide_df.columns)
    cells = [[m] + list(wide_df.loc[m].values) for m in wide_df.index]
    tbl = ax.table(cellText=cells, colLabels=col_labels,
                   loc='center', cellLoc='center', colLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.5)
    # Header styling.
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor('#444444')
        tbl[0, j].set_text_props(color='white', weight='bold')
    # Highlight the MLP row.
    for i, m in enumerate(wide_df.index, start=1):
        if m == highlight_row:
            for j in range(len(col_labels)):
                tbl[i, j].set_facecolor('#e6f4ea')
                tbl[i, j].set_text_props(weight='bold')
    fig.tight_layout()
    return fig


def _heatmap_fig(r_numeric):
    fig, ax = plt.subplots(figsize=(1.2 + 1.1 * len(r_numeric.columns),
                                    0.55 * len(r_numeric) + 1.5))
    data = r_numeric.values
    im = ax.imshow(data, aspect='auto', cmap='viridis',
                   vmin=float(np.nanmin(data)), vmax=float(np.nanmax(data)))
    ax.set_xticks(range(len(r_numeric.columns)))
    ax.set_xticklabels(r_numeric.columns, rotation=20, ha='right')
    ax.set_yticks(range(len(r_numeric.index)))
    ax.set_yticklabels(r_numeric.index)
    ax.set_title('Pearson r heatmap (mean across folds)', fontweight='bold')
    mid = float(np.nanmean(data))
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            v = data[i, j]
            if np.isnan(v):
                continue
            ax.text(j, i, f'{v:.3f}', ha='center', va='center',
                    color='white' if v < mid else 'black', fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    return fig


def _rank_strip_fig(csv_path):
    """For each response, show each model's per-fold Pearson r as dots,
    making it visually obvious where MLP sits."""
    df = pd.read_csv(csv_path)
    df = df[df['model'].isin(CANONICAL_MODELS)].copy()
    responses = [n for (_, n) in RESPONSES
                 if n in df['response_name'].unique()]
    models = [m for m in CANONICAL_MODELS if m in df['model'].unique()]
    rng = np.random.default_rng(0)
    n_resp = len(responses)
    fig, axes = plt.subplots(1, n_resp, figsize=(2.4 * n_resp + 1, 4.5),
                             sharey=False)
    if n_resp == 1:
        axes = [axes]
    for ax, resp in zip(axes, responses):
        sub = df[df['response_name'] == resp]
        for mi, m in enumerate(models):
            vals = sub[sub['model'] == m]['pearson_r'].values
            if len(vals) == 0:
                continue
            jitter = rng.uniform(-0.12, 0.12, len(vals))
            color = 'seagreen' if m == 'MLP' else 'steelblue'
            ax.scatter(np.full_like(vals, mi, dtype=float) + jitter, vals,
                       color=color, alpha=0.75, s=22)
            ax.hlines(vals.mean(), mi - 0.25, mi + 0.25,
                      colors='red', linewidth=1.5)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(models, rotation=35, ha='right', fontsize=7)
        ax.set_title(resp, fontsize=10, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
    axes[0].set_ylabel('Pearson r (per fold)', fontsize=10)
    fig.suptitle('Per-fold dispersion per response — red bar = mean, '
                 'MLP = green',
                 fontsize=11)
    fig.tight_layout()
    return fig


def write_pdf(pdf_path, r_wide, rmse_wide, r_numeric, csv_path, args,
              conc, conc_code):
    """Render the 12-marker benchmark PDF report (tables, heatmap, ranking strip)."""
    with PdfPages(pdf_path) as pdf:
        # Title / config.
        fig, ax = plt.subplots(figsize=(11, 8.5))
        ax.axis('off')
        ax.text(0.5, 0.93, 'Multi-Response Non-Linear Model Benchmark',
                ha='center', va='center',
                fontsize=20, fontweight='bold', transform=ax.transAxes)
        ax.text(0.5, 0.87,
                f'{len(RESPONSES)} responses  @  {conc:g} ng/mL EGF',
                ha='center', va='center', fontsize=13, transform=ax.transAxes)

        # Rank each model by cross-response mean Pearson r.
        mean_r = r_numeric.mean(axis=1).sort_values(ascending=False)
        best = mean_r.idxmax()
        lines = [
            f'Responses         : {[n for _, n in RESPONSES]}',
            f'Concentration     : {conc:g} ng/mL EGF  (conc_code={conc_code})',
            f'K-fold            : k={args.k_folds}   seed={args.seed}',
            f'Models            : {list(r_wide.index)}',
            '',
            'MLP config (matches validation_study defaults):',
            f'  hidden_size    = {args.hidden_size}',
            f'  dropout        = {args.dropout}',
            f'  weight_decay   = {args.weight_decay}',
            f'  lr             = {args.lr}',
            f'  max epochs     = {args.n_epochs}    patience = {args.patience}',
            '  (20% of each train fold reserved for early-stopping val)',
            '',
            'Headline — mean Pearson r across all responses:',
        ]
        for m in mean_r.index:
            marker = ' <- best' if m == best else ''
            lines.append(f'  {m:<22}  {mean_r[m]:.3f}{marker}')
        ax.text(0.07, 0.76, '\n'.join(lines), ha='left', va='top',
                fontsize=10, family='monospace', transform=ax.transAxes)
        pdf.savefig(fig); plt.close(fig)

        pdf.savefig(_table_fig(
            r_wide,
            'Pearson r — mean ± std across 5 folds '
            '(last column: cross-response mean)')); plt.close()
        pdf.savefig(_table_fig(
            rmse_wide,
            'RMSE — mean ± std across 5 folds '
            '(last column: cross-response mean)')); plt.close()
        pdf.savefig(_heatmap_fig(r_numeric)); plt.close()
        pdf.savefig(_rank_strip_fig(csv_path)); plt.close()
    print(f'Wrote PDF -> {pdf_path}', flush=True)


# -------------------------------------------------------------- CLI / main ---

def parse_arguments():
    """Parse CLI arguments for the multi-response benchmark."""
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--conc_code', type=int, default=1,
                   help='Index into prepare_data.CONCENTRATION '
                        '(1 -> 1 ng/mL, 3 -> 10 ng/mL, etc.). '
                        'Output files are tagged with the resulting '
                        'concentration so multiple runs coexist.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--k_folds', type=int, default=5)
    p.add_argument('--hidden_size', type=int, default=256)
    p.add_argument('--dropout', type=float, default=0.5)
    p.add_argument('--weight_decay', type=float, default=0.002)
    p.add_argument('--lr', type=float, default=0.0002)
    p.add_argument('--n_epochs', type=int, default=6000)
    p.add_argument('--patience', type=int, default=500)
    p.add_argument('--device', type=str, default='auto',
                   choices=['auto', 'cpu', 'mps', 'cuda'])
    p.add_argument('--mlp_log_every', type=int, default=500)
    p.add_argument('--gpu', action='store_true',
                   help='Run KNN on GPU (identical algorithm, faster) and '
                        'replace SVR (RBF) with Nyström-approximated RBF '
                        'Kernel Ridge on GPU (different algorithm, reported '
                        'under a different name).')
    p.add_argument('--resume', action='store_true',
                   help='Skip (response, model, fold) triples already '
                        'present in the output CSV.')
    p.add_argument('--skip', type=str, default='',
                   help='Comma-separated model names to skip entirely.')
    p.add_argument('--only', type=str, default='',
                   help='Comma-separated model names to run exclusively.')
    p.add_argument('--report_only', action='store_true',
                   help='Skip all fitting — just regenerate reports '
                        'from the existing per-fold CSV.')
    return p.parse_args()


def main():
    """Entry point: benchmark all 12 markers at one EGF concentration."""
    args = parse_arguments()
    warnings.filterwarnings('ignore', category=ConvergenceWarning)

    os.makedirs(OUT_DIR, exist_ok=True)
    device = pick_device(args.device)
    conc_code = int(args.conc_code)
    conc = pd_mod.CONCENTRATION[conc_code]
    tag = conc_tag(conc_code)

    def _out(suffix):
        return os.path.join(OUT_DIR,
                            f'benchmark_multi_response_{tag}{suffix}')

    csv_path = _out('.csv')
    tex_path = _out('.tex')
    pdf_path = _out('.pdf')
    r_summary_path = _out('_pearson_r.csv')
    rmse_summary_path = _out('_rmse.csv')
    print(f'[config] conc_code={conc_code} -> {conc:g} ng/mL EGF  '
          f'(output tag="{tag}")', flush=True)

    if not args.report_only:
        prepare_caches(conc_code, RESPONSES)
        t0 = time.time()
        run_multi_response_benchmark(args, device, csv_path, conc_code)
        print(f'\nTotal benchmark runtime: {fmt_time(time.time() - t0)}',
              flush=True)

    if not os.path.exists(csv_path):
        raise RuntimeError(
            f'No per-fold CSV at {csv_path} — nothing to report.')

    r_wide, rmse_wide, r_numeric, model_order, resp_order = \
        build_wide_tables(csv_path)
    r_wide.to_csv(r_summary_path)
    rmse_wide.to_csv(rmse_summary_path)
    print(f'Wrote CSV -> {r_summary_path}', flush=True)
    print(f'Wrote CSV -> {rmse_summary_path}', flush=True)
    write_latex(tex_path, r_wide, resp_order, conc)
    write_pdf(pdf_path, r_wide, rmse_wide, r_numeric, csv_path, args,
              conc, conc_code)

    print('\n' + '=' * 80, flush=True)
    print('CROSS-RESPONSE SUMMARY — mean Pearson r (averaged over responses)',
          flush=True)
    print('=' * 80, flush=True)
    mean_r = r_numeric.mean(axis=1).sort_values(ascending=False)
    for m, v in mean_r.items():
        print(f'  {m:<22}  r̄ = {v:.4f}', flush=True)
    print('\nDone.', flush=True)


if __name__ == '__main__':
    main()
