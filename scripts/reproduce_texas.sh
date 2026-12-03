#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DSNN_ROOT:?Set DSNN_ROOT to the pinned upstream DSNN checkout}"
python datasets/benchmarks.py fetch --datasets texas --dsnn-root "$DSNN_ROOT"
python -m experiments.run_dsnn_assignment_audit --upstream-root "$DSNN_ROOT" \
  --modes native fixed resampled --folds 10 --epochs 1500 --early-stopping 200 \
  --stochastic-eval-samples 8 --out-dir results/directed_snn --resume
mkdir -p results/raw
cp results/directed_snn/train_raw.csv results/raw/directed_snn.csv
python scripts/summarize_paper_results.py --directed-only --raw-dir results/raw --out-dir outputs/summaries
