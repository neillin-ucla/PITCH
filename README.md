# PITCH — Parsing Integrated-gradients and Trees to Create Hypotheses

Reference implementation for the MLP + Integrated Gradients + Decision Tree
framework from *"Mapping Non-Linear Regulatory Hierarchies via Predictive
Feature Attribution and Language Model Synthesis."*

PITCH models paired single-cell multi-omic data with a multilayer perceptron
(MLP), uses **Integrated Gradients (IG)** to compute cell-specific feature
attributions, and fits a **decision tree (DT)** to convert those continuous
attributions into discrete, interpretable regulatory rules. This repository
contains the modeling core — the MLP fitting, IG attribution, and decision-tree
logic extraction — for all five datasets in the paper.

> **Scope.** This repository covers the quantitative pipeline (MLP → IG → DT)
> and the regression benchmark. The downstream LLM hypothesis-synthesis stage is
> not included here.

## Highlights

- **One shared library** (`pitch/`) — no per-dataset copy-paste of the model,
  training loop, IG, or tree code.
- **GPU-accelerated** — training and IG run on Apple **MPS** or **CUDA**
  automatically (`--device auto`), falling back to CPU. The original scripts
  were hardcoded to CPU; on an Apple-silicon laptop the heavy pipelines now run
  in seconds-to-minutes instead of much longer.
- **Lightweight data** — raw inputs (~9 GB) are distilled to ~311 MB of exactly
  what the pipelines consume (see [`data/README.md`](data/README.md)).
- **Reproducible** — every pipeline writes a JSON report with the headline
  metrics and the extracted decision-tree rules.

## Repository layout

```
PITCH/
├── pitch/                  # shared library
│   ├── device.py           #   device selection (auto MPS/CUDA/CPU) + seeding
│   ├── models.py           #   MLP / EGF-encoder / synthetic architectures
│   ├── train.py            #   GPU-aware full-batch training loops
│   ├── ig.py               #   Integrated Gradients (batched, zero baseline)
│   ├── tree.py             #   CART logic extraction + leaf precision/Gini
│   ├── metrics.py          #   Pearson r / R² / RMSE
│   └── pipeline.py         #   unified tabular MLP→IG→DT runner
├── pipelines/
│   ├── synthetic/run_synthetic.py   # analytic ground-truth check
│   ├── egf/run_egf.py               # EGF→pERK (centerpiece)
│   ├── gaba/run_gaba.py             # patch-seq input resistance
│   ├── cosmx/run_cosmx.py           # spatial Ki-67 (+ dropout robustness)
│   └── cite/run_cite.py             # CITE-seq CD45RA
├── benchmarking/           # MLP vs 6 regressors, 12 markers, 5-fold CV
├── data/                   # distilled inputs + preprocessing scripts
├── results/                # per-pipeline JSON reports + decision-tree figures
└── docs/                   # expected_results.md
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or:  pip install -e .
```

Python 3.11–3.14. PyTorch picks the best available backend at runtime
(Apple MPS, CUDA, or CPU). `pip install -e .` additionally makes `import pitch`
work from anywhere. The optional preprocessing dependencies (`h5py`, `openpyxl`)
are only needed to re-distil data from the raw sources — **the distilled inputs
are already included** under `data/`, so the pipelines run out of the box.

## Running the pipelines

Reproduce **everything** with one command:

```bash
./run_all.sh                 # all pipelines + benchmark (DEVICE=cpu to force CPU)
```

Or run pipelines individually — each is a self-contained entry point that loads
its distilled data, trains on the selected device, and writes a report to
`results/<name>/`:

```bash
python pipelines/synthetic/run_synthetic.py          # ~1 min
python pipelines/gaba/run_gaba.py                    # ~20 s  (MPS)
python pipelines/cosmx/run_cosmx.py                  # ~1 min (MPS)
python pipelines/cosmx/run_cosmx.py --dropout-sim    # feature-dropout robustness
python pipelines/cite/run_cite.py                    # 40k epochs
python pipelines/egf/run_egf.py                      # 40k epochs (centerpiece)
```

Common flags: `--device {auto,mps,cuda,cpu}`, `--epochs N`.

### Regression benchmark

```bash
cd benchmarking
python prepare_data.py --conc_code 3 --all_responses   # build caches from distilled EGF
python benchmark_multi_response.py --conc_code 3        # 12 markers × 7 models × 5-fold CV
python render_multi_response_summary.py --conc_code 3   # residual-capture heatmap + tables
```

## What to expect

Each pipeline writes a JSON report and a decision-tree figure to
`results/<name>/`. On a GPU (Apple MPS / CUDA) you should see roughly the
following — exact values shift a little with device and seed, but the
qualitative outcome is stable, so these make good sanity checks that a run
worked:

| Pipeline | What you should see |
|---|---|
| `synthetic` | MLP fit R² > 0.99; Integrated Gradients flags **x₁** as the dominant regulator; the tree recovers the extreme-x₁ boundaries (\|x₁\| ≈ 1.6–1.75) |
| `gaba` | input-resistance Pearson **r ≈ 0.76** (above the linear baseline); top IG feature **Fxyd6**; tree splits on the interneuron markers **Cnr1 / Coro6** |
| `cosmx` | Ki-67 Pearson **r ≈ 0.6** (above linear); top IG feature **PTMA**; tree built from **HNRNPA2B1** + ribosomal/tubulin genes. `--dropout-sim` shows the MLP degrading gracefully as features are removed |
| `cite` | CD45RA Pearson **r ≈ 0.8** (above linear); top IG features **GNLY / NKG7 / GZMA**; tree splits **NKG7 → GZMB** into mature vs. primed cytotoxic states |
| `egf` | MLP beats the linear baseline at **every** EGF dose (largest gap at low dose); top IG features **Actin & EEA1** at 10 ng/mL; tree splits **Paxillin → YAP → PCNA** with a target-zone leaf around **0.9** precision (the negative control does not form a clean zone) |
| `benchmark` | the **MLP ranks first** across the 12 markers and is the only model that improves on the linear baseline on average |

For the full per-dataset breakdown produced by these scripts, see
[`docs/expected_results.md`](docs/expected_results.md).

## Implementation notes

A few configuration details of this reference implementation, noted so the code
is easy to follow alongside the manuscript:

- **Linear layers include a bias term.** The networks use PyTorch's default
  `nn.Linear`; the manuscript's `f(X) = σ(X W₀) W₁` is the usual compact
  notation in which the bias is not written out. Pass `no_bias=True` to omit it.
- **EGF condition encoder width** is set by the `n_models` argument (the shared
  latent that the six dose embeddings index into); this implementation uses
  `n_models = 6`. It is a single argument you can adjust.
- **Decision-tree class weighting** is configurable. For the EGF tree the
  pipeline reports both the 4× positive-class weight described in the Methods and
  an unweighted fit, so you can compare the two.

These are configuration and notation choices; they do not change the qualitative
results.

## Citation

If you use this code, please cite the associated paper (metadata in
[`CITATION.cff`](CITATION.cff)):

> Chen, J.C.C., Hong, Y., Bermudez, A., Hu, J.K., Hsieh, C.-J., Lin, N.Y.C.
> *Mapping Non-Linear Regulatory Hierarchies via Predictive Feature Attribution
> and Language Model Synthesis.*

## License

Released under the [MIT License](LICENSE).

