# Run LRN-Evaluation

Run the commands from the repository root. The primary workflow trains the controlled frames, fits the five-benchmark DNSD grid, runs the NSD comparison and computes the paper tables. The directed Texas experiment has its own upstream environment. [Training settings and seeds](training-settings.md) · [Upstream model credits and licenses](third-party.md#model-implementations)

## DNSD environment

The DNSD and NSD experiments ran on Ubuntu 20.04 with Python 3.11.15, PyTorch 2.7.1 with CUDA 12.8 and PyTorch Geometric 2.6.1. The reported GPU was an NVIDIA RTX 4090. Create a clean environment and install the upstream model at its recorded revision.

```bash
conda create -n lrn python=3.11.15 -y
conda activate lrn
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install torch-geometric==2.6.1 -e ".[benchmarks]"
git clone https://github.com/remibourgerie/deep-neural-sheaf-diffusion.git external/dnsd
git -C external/dnsd checkout --detach 09e03121bc28c3e38deae650cafe1eb23ff7043e
export DNSD_ROOT="$PWD/external/dnsd"
```

## Primary workflow

In the DNSD environment, run

```bash
bash scripts/reproduce_primary.sh
```

The script downloads and verifies the five public benchmarks in `datasets/benchmarks/`. To reuse an existing PyG cache laid out in the same way, set `DATA_ROOT` to its absolute path. Run the same command to resume a stopped run. For the DNSD/NSD candidate grid alone, use `bash scripts/run_dnsd_grid.sh` after fetching the benchmarks. The selected Full and Resampled-F refits save PyTorch state dictionaries in `results/resampling_decomposition/checkpoints/`.

To train just the Full Minesweeper checkpoint at its published rate (split and seed 0), use

```bash
python datasets/benchmarks.py fetch --datasets minesweeper
python -m experiments.run_resampling_decomposition --upstream-root "$DNSD_ROOT" \
  --data-root "$PWD/datasets/benchmarks" --selected-rates configs/selected_learning_rates.csv \
  --datasets minesweeper --split-indices 0 --families full --out-dir results/minesweeper_full --resume
```

## Directed transfer on Texas

```bash
git clone https://github.com/hakanaktas0/DSNN.git external/dsnn
git -C external/dsnn checkout --detach 254a6646618b4df54dab63a48015e280f7223140
export DSNN_ROOT="$PWD/external/dsnn"
conda env create -f "$DSNN_ROOT/environment.yml"
conda activate dsnn
bash scripts/reproduce_texas.sh
```

The launcher installs the Texas graph and split files in the layout used by the pinned DSNN checkout and fits all three assignment modes. Its environment uses Python 3.9, PyTorch 2.1 and CUDA 12.1.

## Reading the results

| Evaluation | Quantity | Implementation |
|---|---|---|
| Learned | RMS movement of map-predictor parameters between initialization and the selected checkpoint | `parameter_vector` in `experiments/run_upstream_dnsd_audit.py` |
| Relied upon | Test-score drop, prediction flips and logit changes after a frozen-checkpoint map intervention | `AuditedSheaf._transform` in `lrn_evaluation/_dnsd.py` and `evaluate` in the audit runner |
| Necessary relative to the controls | Paired Full-minus-control score after retraining and split-wise learning-rate selection | `make_model`, `train_one`, `scripts/summarize_paper_results.py` |

For the five-benchmark DNSD results, start with `outputs/summaries/dnsd_absolute.csv` (scores), `outputs/summaries/checkpoint_diagnostics.csv` (fixed-checkpoint drops), and `outputs/summaries/dnsd_paired.csv` (matched retraining).

The launchers write per-fit and intervention data to `results/raw/` and tables to `outputs/summaries/`. `dnsd_absolute.csv` contains the ten-split means and sample SDs for each design. `dnsd_paired.csv` contains 35 paired comparisons, ordinary paired 95% intervals, simultaneous intervals across the seven controls within each dataset, and Holm adjustment across the five Full-minus-Resampled-F tests. `dnsd_strongest_control.csv` gives the smallest advantage across the seven controls and the corresponding simultaneous bounds.

`checkpoint_diagnostics.csv`, `nsd_anchor.csv`, the two frame summaries, `resampling_inference.csv`, `optimization_seeds.csv` and the two `directed_snn_*.csv` files report the remaining evaluations. Roman-Empire's layer and edge-subset measurements are in `results/raw/map_diagnostics.csv` and `results/raw/roman_strata.csv`. After the primary and Texas workflows finish, rebuild their tables using

```bash
python scripts/summarize_paper_results.py --raw-dir results/raw --out-dir outputs/summaries
```
