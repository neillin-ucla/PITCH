# Expected Results

The values below are the outputs of running the pipelines in this repository;
each run is also saved to `results/<name>/<name>_report.json`. Runs shown here
use Apple **MPS** (GPU) via `--device auto`.

GPU training is not bit-deterministic, so a re-run lands very close to — but not
exactly on — these numbers (run with `--device cpu` for deterministic output).
The qualitative outcomes — which feature dominates, which splits the tree makes,
and the MLP-vs-linear ordering — are stable, and are the intended check that a
run worked.

---

## 1. Synthetic ground truth

`pipelines/synthetic/run_synthetic.py` — target `f = 2x0 − 3x1² + 5σ(x2)σ(x1+x3)`.

- MLP fit **R² > 0.99** (≈ 0.9998).
- Integrated Gradients ranks **x₁** as the dominant regulator (mean |attr| ≈ 2× the next feature).
- Decision tree trained on **n = 16,000** cells (the lowest-10% x₁-attribution split).
- The tree recovers the extreme-x₁ boundaries — roughly **x₁ > 1.75** and **x₁ ≤ −1.58** — at ≈ 0.99 leaf precision, with an x₃ interaction term in the mid-x₁ regime.

---

## 2. GABA patch-seq — input resistance

`pipelines/gaba/run_gaba.py` — top-1000 variable genes → 512-hidden MLP, 2000 epochs.

- Input-resistance Pearson **r ≈ 0.76**, above the linear baseline (**≈ 0.70**).
- Top IG feature **Fxyd6** (Kcnq5 next).
- Decision tree splits on the CGE/MGE interneuron markers (**Cnr1, Coro6**, …), best-leaf precision ≈ 0.9. The exact tree topology shifts slightly between runs but recovers the same interneuron-subclass logic.

---

## 3. CosMx spatial — Ki-67

`pipelines/cosmx/run_cosmx.py` — 500 genes → 512-hidden MLP, 2000 epochs.

- Ki-67 Pearson **r ≈ 0.63**, above the linear baseline (**≈ 0.60**).
- Top IG feature **PTMA** (CKS2 also high).
- Decision tree built from **HNRNPA2B1** + ribosomal/tubulin genes, best-leaf precision ≈ 0.9.

### Dropout robustness (`--dropout-sim`)

Retraining with a fraction of features randomly removed:

| Features removed | Features kept | MLP r | Linear r |
|---|---|---|---|
| 0%  | 500 | 0.632 | 0.599 |
| 30% | 350 | 0.606 | 0.592 |
| 50% | 250 | 0.581 | 0.575 |
| 70% | 150 | 0.556 | 0.568 |
| 90% |  50 | 0.477 | 0.524 |

The MLP degrades gracefully, still predicting Ki-67 (r ≈ 0.56) after losing 70% of the features.

---

## 4. CITE-seq — CD45RA

`pipelines/cite/run_cite.py` — 1500 HVG → 256-hidden MLP, 40000 epochs.

- CD45RA Pearson **r ≈ 0.79**, above the linear baseline (**≈ 0.78**).
- Top IG features **GNLY, NKG7, GZMA** (CST3, S100A12 next) — the cytotoxic gating machinery.
- Decision tree splits **NKG7 → GZMB**, separating a GZMB-high (mature) from a GZMB-low (primed) cytotoxic state; best-leaf precision ≈ 0.95.

---

## 5. EGF → pERK (centerpiece)

`pipelines/egf/run_egf.py` — EGF-encoder MLP (510 → 256, n_models = 6), 40000 epochs;
IG at 10 ng/mL on 20,000 cells; decision tree on the 22-feature mechanobiology panel.

Per-EGF-dose test Pearson r (MLP vs. linear baseline):

| EGF (ng/mL) | 0 | 1 | 6.25 | 10 | 25 | 100 |
|---|---|---|---|---|---|---|
| MLP    | 0.735 | 0.766 | 0.884 | 0.924 | 0.929 | 0.934 |
| Linear | 0.649 | 0.675 | 0.863 | 0.885 | 0.858 | 0.920 |

The MLP beats the linear baseline at every dose, with the largest margin at
sub-saturating EGF (1 ng/mL ≈ +0.09; 10 ng/mL ≈ +0.04) and the smallest at
saturation (100 ng/mL ≈ +0.01).

- Top IG features at 10 ng/mL: **Actin** and **EEA1**.
- Decision tree (top-10% Actin attribution) splits on **Cytoplasmic Paxillin → Nuclear YAP → PCNA**, with a substantial target-zone leaf at ≈ 0.9 precision.
- Negative control (bottom-10% Actin attribution, identical protocol): the tree does **not** form a clean target zone — held-out positive-class precision ≈ 0.3 vs ≈ 0.5 for the target — so the extracted logic reflects Actin's specific predictive value rather than generic variance.

Both decision-tree precisions are recorded in `results/egf/egf_report.json`.

---

## 6. Regression benchmark

`benchmarking/` — MLP vs OLS, kNN (k=20), SVR (RBF), RandomForest,
HistGradientBoosting, LightGBM; 12 markers at 10 ng/mL, 5-fold CV.

Cross-marker ranking (mean test Pearson r over the 12 markers):

| Rank | Model | mean r | markers won |
|---|---|---|---|
| 1 | **MLP** | **0.854** | **10 / 12** |
| 2 | Linear (OLS) | 0.842 | 2 |
| 3 | LightGBM | 0.841 | 0 |
| 4 | SVR (RBF) | 0.839 | 0 |
| 5 | HistGradientBoosting | 0.838 | 0 |
| 6 | RandomForest | 0.795 | 0 |
| 7 | KNN (k=20) | 0.703 | 0 |

Residual capture (mean % of the linear model's RSS removed across the 12 markers):

| Model | Residual capture |
|---|---|
| **MLP** | **+8.3%** |
| LightGBM | −0.9% |
| HistGradientBoosting | −2.9% |
| RandomForest | −41.4% |
| KNN | −107.6% |

The MLP ranks first and is the only model that improves on the linear baseline
on average — it captures non-additive structure the other regressors miss.

---

## Performance

The pipelines run training + Integrated Gradients through
`pitch.device.pick_device()` (Apple MPS / CUDA / CPU, auto-detected), and the
sklearn benchmark models with `n_jobs=-1`. Wall-clock on an 8-core M-series
laptop (16 GB):

| Pipeline | Epochs | Cells × feat | Time (MPS) |
|---|---|---|---|
| Synthetic | 100 | 20k × 4 | ~60 s |
| GABA | 2000 | 3.4k × 1000 | 18 s |
| CosMx | 2000 | 30k × 500 | ~60 s |
| CosMx dropout (5×) | 5×2000 | 30k × ≤500 | 183 s |
| CITE | 40000 | 8.6k × 1500 | 306 s |
| EGF | 40000 | 145k × 510 | 2875 s |

GABA runs in **18 s on MPS vs ~111 s on CPU** (~6×); the gap is larger for the
wider/deeper datasets (EGF, CosMx). The decision-tree logic is stable across
backends — the GABA tree recovers the same Coro6/Cnr1 splits and ≈ 0.9 leaf
precision on both CPU and MPS — so the speed-up does not change the conclusions.

Data is distilled to compact inputs (~311 MB total): the EGF input is a 282 MB
array and the CosMx/CITE tables load from parquet in < 0.25 s.
