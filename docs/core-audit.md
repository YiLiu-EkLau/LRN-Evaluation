# Run LRN-Evaluation

Run the commands from the repository root. The primary workflow trains the controlled frames, fits the five-benchmark DNSD grid, runs the NSD comparison and computes the paper tables. The directed Texas experiment has its own upstream environment. [Training settings and seeds](training-settings.md) · [Upstream model credits and licenses](third-party.md#model-implementations)

## DNSD environment

The DNSD and NSD experiments used an NVIDIA RTX 4090, Ubuntu 20.04, Python 3.11.15, PyTorch 2.7.1 with CUDA 12.8, and PyTorch Geometric 2.6.1. Create a clean environment and install the upstream model at its recorded revision.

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

Open the CSV files in `outputs/summaries/` after running the primary workflow.

| Measurement | File | What to read |
| --- | --- | --- |
| Learned | `checkpoint_diagnostics.csv` | `parameter_move_rms` gives the mean RMS change in map-predictor weights from initialization to the selected checkpoint. |
| Relied Upon | `checkpoint_diagnostics.csv` | `identity_score_drop`, `shuffle_score_drop` and `mean_score_drop` give the loss in test score under each intervention. `flip_rate` and `logit_l2` describe prediction changes under layer-mean replacement. |
| Test performance after retraining | `dnsd_absolute.csv` | Mean test score and sample SD for each map family over ten splits. |
| Necessary relative to the controls | `dnsd_paired.csv` | `mean` gives the paired Full-minus-control difference. The file includes individual and simultaneous 95% bounds and the Holm-adjusted p-value for Full versus Resampled-F across datasets. |
| Full versus its strongest control | `dnsd_strongest_control.csv` | Smallest mean advantage of Full across the seven controls, with simultaneous bounds. |

The same directory contains the NSD comparison (`nsd_anchor.csv`), frame experiments (`label_only_frame.csv`, `correspondence_frame.csv`), inference averaging (`resampling_inference.csv`) and seed sensitivity (`optimization_seeds.csv`). The Texas workflow adds the `directed_snn_*.csv` tables. Per-fit records and the Roman-Empire diagnostics (`map_diagnostics.csv` and `roman_strata.csv`) are in `results/raw/`.

After the primary and Texas workflows finish, rebuild their tables using

```bash
python scripts/summarize_paper_results.py --raw-dir results/raw --out-dir outputs/summaries
```
