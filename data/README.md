# Data

This directory holds the **distilled, pipeline-ready** inputs for each dataset.
The large raw sources (a 7.6 GB MATLAB file, 180 MB Excel sheets, AnnData
`.h5ad` objects) have been preprocessed down to only the arrays each pipeline
actually consumes, then dropped. Every distillation step is reproducible from
the scripts in [`preprocessing/`](preprocessing/).

| Dataset | File | Shape | Size | From (raw, not shipped) |
|---|---|---|---|---|
| EGF | `egf/egf_features_z510.npy` | 145024 × 510 (f32) | 282 MB | `Data_1.mat` (7.6 GB) |
| EGF | `egf/egf_meta.npz` | egf_idx, 12 responses, names | 6 MB | `Data_1.mat` |
| GABA | `gaba/gaba_gouwens2020.npz` | X 3395×1252, Y 3395×55 | 11 MB | `gouwens2020.pickle` (17 MB) |

(GABA stores all 1252 genes; the pipeline selects the top-1000 by variance and
z-scores them at run time — see "Regenerating" below.)
| CosMx | `cosmx/cosmx_ki67_500genes.parquet` | 30000 × 501 | 7.7 MB | `...Ki67...xlsx` (166 MB) |
| CITE | `cite/cite_cd45ra_1500hvg.parquet` | 8617 × 1501 | 5 MB | `dataset_mod1.h5ad` (187 MB) + xlsx (183 MB) |

**Total: ~311 MB** (from ~9 GB of raw inputs).

## Provenance of the raw data

All raw data is publicly available (see the paper's Key Resources Table):

- **EGF** multiplexed signaling — Kramer et al., 2022, *Science* (DOI 10.1126/science.abf4062)
- **GABA** patch-seq — Gouwens et al., 2020 (Allen Institute, brain-map.org)
- **CosMx** breast cancer spatial — He et al., 2022 (Bruker Spatial Biology)
- **CITE-seq** CBMC — Stoeckius et al., 2017 (OpenProblems `cite-seq_cbmc`)

## Regenerating the distilled files

```bash
# EGF: extract the 510 z-scored features + 12 response markers from Data_1.mat
python data/preprocessing/distill_egf.py --mat /path/to/Data_1.mat --npy /path/to/FeatureData-z-510.npy

# GABA: pickle -> portable npz
python data/preprocessing/distill_gaba.py --pickle /path/to/gouwens2020.pickle

# CosMx / CITE: preprocessed Excel -> parquet
python data/preprocessing/distill_tabular.py --which cosmx
python data/preprocessing/distill_tabular.py --which cite
```

Notes:
- EGF features are z-scored (mean 0, unit variance), so the IG zero-vector
  baseline equals the population-average state.
- CosMx/CITE feature matrices are already standardized in the source Excel; the
  pipelines do not re-standardize them.
- GABA: the pipeline selects the top-1000 highest-variance genes and z-scores
  them at run time (matching the original `convert_data.py`).
