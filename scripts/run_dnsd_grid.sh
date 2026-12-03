#!/usr/bin/env bash
set -euo pipefail

: "${DNSD_ROOT:?Set DNSD_ROOT to the unpacked official DNSD implementation}"
DATA_ROOT="${DATA_ROOT:-$PWD/datasets/benchmarks}"
DATASETS=(roman-empire amazon-ratings questions tolokers minesweeper)
MODELS=(identity diagonal full capacity_full shuffled_full resampled_full layer_shared_full layer_shared_capacity)

for spec in 0p001:0.001 0p003:0.003 0p01:0.01 0p03:0.03; do
  tag="${spec%%:*}"
  lr="${spec##*:}"
  python -m experiments.run_upstream_dnsd_audit \
    --upstream-root "$DNSD_ROOT" --datasets "${DATASETS[@]}" \
    --architectures dnsd --models "${MODELS[@]}" --depths 8 \
    --protocol paired --replicates 10 --epochs 500 --patience 100 \
    --lr "$lr" --wd 5e-4 --stochastic-eval-samples 8 \
    --data-root "$DATA_ROOT" --out-dir "results/grid/dnsd_lr_${tag}" --resume
done

python -m experiments.run_upstream_dnsd_audit \
  --upstream-root "$DNSD_ROOT" --datasets roman-empire minesweeper \
  --architectures nsd --models identity diagonal full capacity_full --depths 8 \
  --protocol paired --replicates 10 --epochs 500 --patience 100 \
  --lr 0.01 --wd 5e-4 --data-root "$DATA_ROOT" \
  --out-dir results/grid/nsd_anchor --resume

python scripts/collate_model_selection.py
