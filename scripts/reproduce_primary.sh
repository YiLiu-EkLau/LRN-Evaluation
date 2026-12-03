#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DNSD_ROOT:?Set DNSD_ROOT to the pinned upstream DNSD checkout}"
export DATA_ROOT="${DATA_ROOT:-$PWD/datasets/benchmarks}"
if [[ "$DATA_ROOT" == "$PWD/datasets/benchmarks" ]]; then
  python datasets/benchmarks.py fetch --datasets roman-empire amazon-ratings questions tolokers minesweeper
fi

mkdir -p results/raw
frame=(--etas 0 .25 .5 .75 1 --seeds 20 --n 1000 --d 6 --frames 8 --signal 2 --noise .75 --resume)
python -m experiments.run_task_alignment_boundary "${frame[@]}" \
  --map-steps 200 --head-steps 300 --capacity-hidden 64 --out results/raw/correspondence_frame.csv
python -m experiments.run_label_only_frame "${frame[@]}" \
  --epochs 1000 --patience 150 --lr .02 --wd .0001 --out-dir results/label_only
cp results/label_only/raw.csv results/raw/label_only_frame.csv

bash scripts/run_dnsd_grid.sh
refit=(--upstream-root "$DNSD_ROOT" --data-root "$DATA_ROOT" --selection-grid results/raw/model_selection_grid.csv
  --families full resampled_full --epochs 500 --patience 100 --wd .0005 --stochastic-val-samples 8
  --eval-draws 16 --eval-ks 1 2 4 8 16 --sample-edges 20000 --resume)
python -m experiments.run_resampling_decomposition "${refit[@]}" --splits 10 --out-dir results/resampling_decomposition
python -m experiments.run_resampling_decomposition "${refit[@]}" --datasets roman-empire questions \
  --split-indices 0 1 2 --optimization-seeds 101 102 103 --out-dir results/optimization_seeds
cp results/resampling_decomposition/train_raw.csv results/raw/resampling_train.csv
cp results/resampling_decomposition/evaluation_raw.csv results/raw/resampling_evaluation.csv
cp results/resampling_decomposition/map_diagnostics_raw.csv results/raw/map_diagnostics.csv
cp results/resampling_decomposition/roman_strata_raw.csv results/raw/roman_strata.csv
cp results/optimization_seeds/train_raw.csv results/raw/optimization_seeds.csv

python scripts/summarize_paper_results.py --skip-directed --raw-dir results/raw --out-dir outputs/summaries
