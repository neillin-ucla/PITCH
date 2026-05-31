#!/usr/bin/env bash
# Reproduce every PITCH result from the distilled data.
# Training + Integrated Gradients run on Apple MPS / CUDA / CPU automatically.
#
# Usage:
#   ./run_all.sh            # all pipelines on the auto-selected device
#   DEVICE=cpu ./run_all.sh # force CPU
#
# The two 40k-epoch pipelines (CITE, EGF) are the slow ones; everything else
# finishes in seconds-to-minutes. Reports land in results/<name>/.
set -euo pipefail
cd "$(dirname "$0")"
DEVICE="${DEVICE:-auto}"

echo "### synthetic (Fig S1) ###"
python3 pipelines/synthetic/run_synthetic.py --device "$DEVICE"

echo "### GABA (Fig 4) ###"
python3 pipelines/gaba/run_gaba.py --device "$DEVICE"

echo "### CosMx (Fig 5A) ###"
python3 pipelines/cosmx/run_cosmx.py --device "$DEVICE"
python3 pipelines/cosmx/run_cosmx.py --device "$DEVICE" --dropout-sim

echo "### CITE (Figs S9-S10) — 40k epochs ###"
python3 pipelines/cite/run_cite.py --device "$DEVICE"

echo "### EGF -> pERK (Figs 2-3) — 40k epochs ###"
python3 pipelines/egf/run_egf.py --device "$DEVICE"

echo "### Benchmark (Fig 2C) — 12 markers x 7 models x 5-fold ###"
cd benchmarking
python3 prepare_data.py --conc_code 3 --all_responses
python3 benchmark_multi_response.py --conc_code 3
python3 render_multi_response_summary.py --conc_code 3
cd ..

echo "### done — see results/ and benchmarking/output/ ###"
