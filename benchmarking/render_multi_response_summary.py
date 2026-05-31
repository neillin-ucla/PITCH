"""
render_multi_response_summary.py

Turns the per-fold benchmark output into two compact figures:

  1) A z-scored heatmap of Pearson r (rows = models, cols = responses).
     Each column is z-scored independently, so the colour shows which
     models perform relatively well/poorly on each response regardless of
     that response's absolute difficulty.

  2) A concise summary table (rows = models, ranked by cross-response mean r)
     showing:
         mean r        mean across 12 responses
         std           std across responses (consistency across readouts)
         min / max     worst / best response for that model
         wins          # responses where the model has the highest r
         ΔOLS          mean r minus OLS mean r (positive = beats linear)

Reads:
  output/benchmark_multi_response.csv

Writes:
  output/benchmark_multi_response_heatmap.pdf
  output/benchmark_multi_response_summary.pdf
  output/benchmark_multi_response_summary.csv
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from mpl_toolkits.axes_grid1 import make_axes_locatable

import prepare_data as pd_mod

# Canonical order matches benchmark_multi_response.CANONICAL_MODELS. Display
# order is bottom-to-top on the heatmap; we place MLP at the bottom so it sits
# in the most visually prominent row (imshow puts row 0 at the top).
MODEL_ORDER = [
    'Linear (OLS)',
    'KNN (k=20)',
    'KernelRidge (RBF-Nystroem-GPU)',
    'RandomForest',
    'HistGradientBoosting',
    'LightGBM',
    'MLP',
]

# Same pathway-grouped response order the user requested on the training axis.
RESPONSE_ORDER = [
    'pRSK', 'pGSK3B', 'pERK', 'pAKT', 'pS6', 'pPI3K',
    'pMEK', 'FoxO1', 'pMTOR', 'pEGFR', 'pFAK', 'FoxO3a',
]

# Short display labels — long model names crush the heatmap axis.
MODEL_SHORT = {
    'Linear (OLS)':                    'Linear (OLS)',
    'KNN (k=20)':                      'KNN',
    'KernelRidge (RBF-Nystroem-GPU)':  'Kernel Ridge',
    'RandomForest':                    'Random Forest',
    'HistGradientBoosting':            'HistGBM',
    'LightGBM':                        'LightGBM',
    'MLP':                             'MLP',
}

def _save_pdf_and_svg(fig, pdf_path):
    """Write both a PDF (archival) and an SVG (Illustrator-editable) for the
    same figure. matplotlib has no EMF backend; SVG is the high-fidelity
    Illustrator-native route (every glyph and patch stays editable)."""
    svg_path = (pdf_path[:-4] + '.svg'
                if pdf_path.lower().endswith('.pdf')
                else pdf_path + '.svg')
    fig.savefig(pdf_path, bbox_inches='tight')
    fig.savefig(svg_path, bbox_inches='tight')


def out_paths(tag):
    base = f'output/benchmark_multi_response_{tag}'
    return {
        'in_csv':       f'{base}.csv',
        'heatmap':      f'{base}_heatmap.pdf',
        'table':        f'{base}_summary.pdf',
        'summary_csv':  f'{base}_summary.csv',
        'rc_heatmap':   f'{base}_residual_capture_heatmap.pdf',
        'rc_csv':       f'{base}_residual_capture.csv',
        'rc_table':     f'{base}_residual_capture_summary.pdf',
        'rc_summary_csv': f'{base}_residual_capture_summary.csv',
    }


def conc_tag(conc_code):
    return f'{pd_mod.CONCENTRATION[conc_code]:g}ngml'


def load_pivot(in_csv):
    """Load the long-format benchmark CSV and pivot to models x responses."""
    df = pd.read_csv(in_csv)
    # Keep only canonical models & pivot to (model x response) means.
    df = df[df['model'].isin(MODEL_ORDER)]
    present = [m for m in MODEL_ORDER if m in df['model'].unique()]
    r_mean = df.groupby(['model', 'response_name'])['pearson_r'].mean() \
               .unstack('response_name') \
               .reindex(index=present, columns=RESPONSE_ORDER)
    return r_mean, present


def draw_heatmap(r_mean, present_models, out_pdf, conc):
    """Rotated 90° relative to the earlier version: rows = responses (in the
    requested pathway-grouped order), columns = models. Each row is z-scored
    independently across the 7 models so colour shows how models rank on that
    response regardless of the response's absolute difficulty. Annotations
    show the raw Pearson r."""
    # Pivot so rows are responses (user's order) and cols are models.
    mat = r_mean.loc[present_models, RESPONSE_ORDER].T  # shape (n_resp, n_model)

    # Per-row z-score. "Per response" in the rotated layout means row-wise.
    row_mean = mat.mean(axis=1)
    row_std = mat.std(axis=1, ddof=0).replace(0, np.nan)
    z = (mat.sub(row_mean, axis=0)).div(row_std, axis=0)

    n_rows, n_cols = mat.shape
    # 'Greens' (white → saturated dark green): sequential, colour-blind
    # friendly in the low–mid range, semantically apt (green = better),
    # and crucially its *low* end is near-white. This makes poorly-scoring
    # cells visually recede into the page, while the MLP column's high
    # z-scores saturate the eye as dark, prominent cells.
    vmin = float(np.nanmin(z.values))
    vmax = float(np.nanmax(z.values))

    fig, ax = plt.subplots(figsize=(0.95 * n_cols + 4.0,
                                    0.70 * n_rows + 2.4))
    im = ax.imshow(z.values, aspect='auto', cmap='Greens',
                   vmin=vmin, vmax=vmax)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([MODEL_SHORT[m] for m in present_models],
                       rotation=30, ha='right', fontsize=13)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(RESPONSE_ORDER, fontsize=13)
    ax.set_title(f'Non-linear model benchmark @ {conc:g} ng/mL EGF\n'
                 'Pearson r (annotated); colour = z-score '
                 'within each response',
                 fontsize=13, fontweight='bold', pad=10)

    # Choose black / white annotation colour by perceived luminance of the
    # underlying viridis cell so numbers remain legible everywhere.
    for i in range(n_rows):
        for j in range(n_cols):
            r_val = mat.values[i, j]
            if np.isnan(r_val):
                continue
            zv = z.values[i, j]
            # Normalize z to [0, 1] within the colorbar range.
            if vmax > vmin:
                norm = (zv - vmin) / (vmax - vmin)
            else:
                norm = 0.5
            # 'Greens' is light at low end, dark at high end — flip text
            # colour at roughly 2/3 so numbers stay legible on the dark
            # saturated cells that mark the best models.
            text_color = 'white' if norm > 0.65 else 'black'
            ax.text(j, i, f'{r_val:.2f}', ha='center', va='center',
                    color=text_color, fontsize=12, fontweight='bold')

    # Colorbar strictly outside the heatmap, thin and to the right, with its
    # own axis appended so it cannot overlap any cell.
    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='4%', pad=0.35)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label('z-score (per response)', fontsize=12)
    cbar.ax.tick_params(labelsize=11)

    fig.tight_layout()
    _save_pdf_and_svg(fig, out_pdf)
    plt.close(fig)
    print(f'Wrote heatmap -> {out_pdf}  (+ .svg for Illustrator)')


def build_summary(r_mean, present_models):
    """Build the per-model Pearson-r and residual-capture summary tables."""
    ols_mean = r_mean.loc['Linear (OLS)'].mean() \
        if 'Linear (OLS)' in r_mean.index else float('nan')
    winners = r_mean.idxmax(axis=0)  # per response, which model has highest r
    win_counts = winners.value_counts().to_dict()

    rows = []
    for m in present_models:
        vals = r_mean.loc[m].values
        rows.append({
            'model': MODEL_SHORT[m],
            'mean_r': float(np.mean(vals)),
            'std_r': float(np.std(vals, ddof=0)),
            'min_r': float(np.min(vals)),
            'max_r': float(np.max(vals)),
            'wins': int(win_counts.get(m, 0)),
            'delta_vs_OLS': float(np.mean(vals) - ols_mean),
        })
    summary = pd.DataFrame(rows)
    summary = summary.sort_values('mean_r', ascending=False).reset_index(drop=True)
    summary['rank'] = summary.index + 1
    summary = summary[['rank', 'model', 'mean_r', 'std_r',
                       'min_r', 'max_r', 'wins', 'delta_vs_OLS']]
    return summary


def draw_summary_table(summary, out_pdf, out_csv, conc):
    summary.to_csv(out_csv, index=False)
    print(f'Wrote summary CSV -> {out_csv}')

    n_rows = len(summary)
    fig, ax = plt.subplots(figsize=(10, 0.55 * n_rows + 2.4))
    ax.axis('off')
    ax.set_title(f'Cross-response model summary @ {conc:g} ng/mL EGF — '
                 f'ranked by mean Pearson r (12 responses, 5-fold CV)',
                 fontsize=12, fontweight='bold', pad=10)

    col_labels = ['Rank', 'Model', 'Mean r', 'Std r',
                  'Min r', 'Max r', 'Wins (of 12)', 'Δ vs OLS']
    cells = []
    for _, r in summary.iterrows():
        cells.append([
            str(int(r['rank'])),
            r['model'],
            f'{r["mean_r"]:.3f}',
            f'{r["std_r"]:.3f}',
            f'{r["min_r"]:.3f}',
            f'{r["max_r"]:.3f}',
            str(int(r['wins'])),
            f'{r["delta_vs_OLS"]:+.3f}',
        ])

    tbl = ax.table(cellText=cells, colLabels=col_labels,
                   loc='center', cellLoc='center', colLoc='center',
                   colWidths=[0.07, 0.22, 0.1, 0.1, 0.1, 0.1, 0.14, 0.12])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.55)
    # Header row.
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor('#444444')
        tbl[0, j].set_text_props(color='white', weight='bold')
    # Highlight the top row (best overall).
    for j in range(len(col_labels)):
        tbl[1, j].set_facecolor('#e6f4ea')
        tbl[1, j].set_text_props(weight='bold')
    # Light shading for any row that beats OLS.
    for i, r in enumerate(summary.itertuples(), start=1):
        if i == 1:
            continue  # already highlighted above
        if r.delta_vs_OLS > 0:
            for j in range(len(col_labels)):
                tbl[i, j].set_facecolor('#f3faf5')

    fig.tight_layout()
    _save_pdf_and_svg(fig, out_pdf)
    plt.close(fig)
    print(f'Wrote summary table -> {out_pdf}  (+ .svg for Illustrator)')


def compute_residual_capture(csv_path):
    """For each (response, non-linear model, fold), compute
        RC_fold = 1 - (RMSE_model_fold / RMSE_linear_fold)^2
             = 1 -  RSS_model_fold / RSS_linear_fold
    i.e. the fraction of the linear model's RSS that the non-linear model
    removes on that fold (same test indices, so n cancels).

    Positive RC means the non-linear model explains structure the linear
    model missed; negative RC means it does worse than linear.

    Returns a long DataFrame with columns:
        response_name, model, rc_mean, rc_std   (aggregated over folds)
    """
    df = pd.read_csv(csv_path)
    df = df[df['model'].isin(MODEL_ORDER)]
    wide = df.pivot_table(index=['response_name', 'fold'],
                          columns='model', values='rmse')
    if 'Linear (OLS)' not in wide.columns:
        raise RuntimeError(
            'Residual capture requires Linear (OLS) rows in the CSV.')
    baseline = wide['Linear (OLS)']
    rc_records = []
    for m in wide.columns:
        if m == 'Linear (OLS)':
            continue
        rc = 1.0 - (wide[m] / baseline) ** 2
        for (resp, fold), v in rc.dropna().items():
            rc_records.append({'response_name': resp, 'model': m,
                               'fold': fold, 'rc': float(v)})
    rc_long = pd.DataFrame(rc_records)
    agg = rc_long.groupby(['model', 'response_name']).agg(
        rc_mean=('rc', 'mean'),
        rc_std=('rc', 'std'),
        n_folds=('rc', 'size'),
    ).reset_index()
    return rc_long, agg


def draw_residual_capture_heatmap(rc_agg, out_pdf, conc):
    """Heatmap: rows = responses (user's order), cols = non-linear models.
    Cells show mean residual capture (as percent) vs Linear (OLS).

    Values are clipped at 0 for colour (negative = no improvement = white);
    annotations show the signed value so the reader sees where models do
    worse than linear. Percentage units — more intuitive than fractions."""
    present_nonlinear = [m for m in MODEL_ORDER
                         if m != 'Linear (OLS)' and m in rc_agg['model'].unique()]
    mat = rc_agg.pivot(index='response_name', columns='model',
                       values='rc_mean') \
                .reindex(index=RESPONSE_ORDER, columns=present_nonlinear)
    mat_pct = mat * 100.0

    n_rows, n_cols = mat_pct.shape
    # Colour: 0% → white, positive → saturated green; negatives stay white
    # so the figure *visually* emphasizes where non-linear beats linear.
    vmin = 0.0
    vmax = float(np.nanmax(mat_pct.values))
    vmax = max(vmax, 5.0)  # minimum dynamic range so small positives show

    fig, ax = plt.subplots(figsize=(0.95 * n_cols + 4.0,
                                    0.70 * n_rows + 2.4))
    im = ax.imshow(np.clip(mat_pct.values, vmin, vmax),
                   aspect='auto', cmap='Greens', vmin=vmin, vmax=vmax)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels([MODEL_SHORT[m] for m in present_nonlinear],
                       rotation=30, ha='right', fontsize=13)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(RESPONSE_ORDER, fontsize=13)
    ax.set_title(f'Residual capture vs Linear (OLS) @ {conc:g} ng/mL EGF\n'
                 r'$1 - \mathrm{RSS}_{\mathrm{model}} / '
                 r'\mathrm{RSS}_{\mathrm{linear}}$, per response '
                 '(mean over 5 folds, %)',
                 fontsize=13, fontweight='bold', pad=10)

    for i in range(n_rows):
        for j in range(n_cols):
            v = mat_pct.values[i, j]
            if np.isnan(v):
                continue
            # Luminance-aware text colour, matching the other heatmap.
            clipped = max(vmin, min(vmax, v))
            norm = (clipped - vmin) / (vmax - vmin) if vmax > vmin else 0.0
            text_color = 'white' if norm > 0.65 else 'black'
            ax.text(j, i, f'{v:+.1f}%', ha='center', va='center',
                    color=text_color, fontsize=12, fontweight='bold')

    divider = make_axes_locatable(ax)
    cax = divider.append_axes('right', size='4%', pad=0.35)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label('Residual capture (%)  —  clipped at 0',
                   fontsize=12)
    cbar.ax.tick_params(labelsize=11)

    fig.tight_layout()
    _save_pdf_and_svg(fig, out_pdf)
    plt.close(fig)
    print(f'Wrote residual-capture heatmap -> {out_pdf}  '
          f'(+ .svg for Illustrator)')


def build_residual_capture_summary(rc_agg):
    """Per-model summary of residual capture across responses — one row per
    non-linear model, ranked by mean RC (%).

    Columns:
        rank, model, mean_%, std_%, min_%, max_%, wins (# responses RC > 0)
    """
    present = [m for m in MODEL_ORDER
               if m != 'Linear (OLS)' and m in rc_agg['model'].unique()]
    rows = []
    for m in present:
        sub = rc_agg[rc_agg['model'] == m].set_index('response_name')
        sub = sub.reindex(RESPONSE_ORDER).dropna(subset=['rc_mean'])
        vals_pct = sub['rc_mean'].values * 100.0
        rows.append({
            'model':  MODEL_SHORT[m],
            'mean_%': float(np.mean(vals_pct)),
            'std_%':  float(np.std(vals_pct, ddof=0)),
            'min_%':  float(np.min(vals_pct)),
            'max_%':  float(np.max(vals_pct)),
            'wins':   int((vals_pct > 0).sum()),
            'n_responses': int(len(vals_pct)),
        })
    summary = pd.DataFrame(rows).sort_values('mean_%', ascending=False) \
                                .reset_index(drop=True)
    summary.insert(0, 'rank', summary.index + 1)
    return summary


def draw_residual_capture_summary(summary, out_pdf, out_csv, conc):
    """Render the per-model residual-capture summary as a paper-ready PDF
    and CSV. Best model tinted green, any model with positive mean RC
    (i.e. improves on OLS on average) tinted pale green."""
    summary.to_csv(out_csv, index=False)
    print(f'Wrote residual-capture summary CSV -> {out_csv}')

    n_rows = len(summary)
    fig, ax = plt.subplots(figsize=(10, 0.55 * n_rows + 2.4))
    ax.axis('off')
    ax.set_title(f'Residual capture vs Linear (OLS) @ {conc:g} ng/mL EGF — '
                 f'ranked by mean across 12 responses '
                 f'(1 − RSS_model / RSS_linear, %)',
                 fontsize=12, fontweight='bold', pad=10)

    col_labels = ['Rank', 'Model', 'Mean %', 'Std %',
                  'Min %', 'Max %', 'Wins (of 12)']
    cells = []
    for _, r in summary.iterrows():
        cells.append([
            str(int(r['rank'])),
            r['model'],
            f'{r["mean_%"]:+.1f}',
            f'{r["std_%"]:.1f}',
            f'{r["min_%"]:+.1f}',
            f'{r["max_%"]:+.1f}',
            f'{int(r["wins"])}/{int(r["n_responses"])}',
        ])

    tbl = ax.table(cellText=cells, colLabels=col_labels,
                   loc='center', cellLoc='center', colLoc='center',
                   colWidths=[0.07, 0.24, 0.12, 0.10, 0.12, 0.12, 0.14])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.55)
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor('#444444')
        tbl[0, j].set_text_props(color='white', weight='bold')
    # Top row (best) — bold green.
    for j in range(len(col_labels)):
        tbl[1, j].set_facecolor('#e6f4ea')
        tbl[1, j].set_text_props(weight='bold')
    # Any row that beats OLS on average → pale green tint.
    for i, r in enumerate(summary.itertuples(), start=1):
        if i == 1:
            continue
        if getattr(r, '_3', None) is not None:
            # fallback via positional access since 'mean %' has a space
            pass
        mean_pct = summary.loc[i - 1, 'mean_%']
        if mean_pct > 0:
            for j in range(len(col_labels)):
                tbl[i, j].set_facecolor('#f3faf5')

    fig.tight_layout()
    _save_pdf_and_svg(fig, out_pdf)
    plt.close(fig)
    print(f'Wrote residual-capture summary table -> {out_pdf}  '
          f'(+ .svg for Illustrator)')


def save_residual_capture_csv(rc_agg, out_csv):
    """Write a wide CSV with percent residual capture per (model, response),
    plus a cross-response mean column."""
    present_nonlinear = [m for m in MODEL_ORDER
                         if m != 'Linear (OLS)' and m in rc_agg['model'].unique()]
    wide = rc_agg.pivot(index='model', columns='response_name',
                        values='rc_mean') \
                 .reindex(index=present_nonlinear, columns=RESPONSE_ORDER)
    wide_pct = (wide * 100.0).round(1)
    wide_pct['mean_%'] = (wide.mean(axis=1) * 100.0).round(1)
    wide_pct.to_csv(out_csv)
    print(f'Wrote residual-capture CSV -> {out_csv}')

    # Also print a compact summary to stdout.
    print('\nResidual-capture summary (mean across 12 responses, % of '
          'linear RSS removed):')
    ranked = wide_pct['mean_%'].sort_values(ascending=False)
    for m, v in ranked.items():
        print(f'  {MODEL_SHORT[m]:<15} {v:+6.1f}%')


def parse_arguments():
    """Parse CLI arguments (which concentration to summarise)."""
    p = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--conc_code', type=int, default=1,
                   help='Index into prepare_data.CONCENTRATION. '
                        'conc_code=1 -> 1 ng/mL, conc_code=3 -> 10 ng/mL.')
    return p.parse_args()


def main():
    """Entry point: render residual-capture heatmaps + summary tables from benchmark output."""
    args = parse_arguments()
    conc_code = int(args.conc_code)
    conc = pd_mod.CONCENTRATION[conc_code]
    tag = conc_tag(conc_code)
    paths = out_paths(tag)
    print(f'[config] conc_code={conc_code} -> {conc:g} ng/mL EGF  '
          f'(tag="{tag}")')

    if not os.path.exists(paths['in_csv']):
        raise FileNotFoundError(
            f'Missing {paths["in_csv"]}. Run '
            f'`benchmark_multi_response.py --conc_code {conc_code}` first.')

    r_mean, present = load_pivot(paths['in_csv'])
    draw_heatmap(r_mean, present, paths['heatmap'], conc)
    summary = build_summary(r_mean, present)
    print('\nCross-response summary:')
    print(summary.to_string(index=False,
                            formatters={'mean_r':  '{:.3f}'.format,
                                        'std_r':   '{:.3f}'.format,
                                        'min_r':   '{:.3f}'.format,
                                        'max_r':   '{:.3f}'.format,
                                        'delta_vs_OLS': '{:+.3f}'.format}))
    draw_summary_table(summary, paths['table'], paths['summary_csv'], conc)

    _rc_long, rc_agg = compute_residual_capture(paths['in_csv'])
    draw_residual_capture_heatmap(rc_agg, paths['rc_heatmap'], conc)
    save_residual_capture_csv(rc_agg, paths['rc_csv'])
    rc_summary = build_residual_capture_summary(rc_agg)
    draw_residual_capture_summary(rc_summary, paths['rc_table'],
                                  paths['rc_summary_csv'], conc)


if __name__ == '__main__':
    main()
