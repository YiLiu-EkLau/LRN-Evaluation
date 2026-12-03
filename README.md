# LRN-Evaluation

Evaluate and benchmark sheaf neural networks on graph datasets.

Yi Liu, University of Science and Technology of China · [arXiv preprint](https://arxiv.org/abs/2607.25387)

## Install

```bash
git clone https://github.com/daoisdao/LRN-Evaluation.git
cd LRN-Evaluation
python -m pip install -e .
```

## Evaluate your model on your own data

Supply a trained checkpoint, your graph, a function `predict(model, graph, mode)` that applies each map intervention, and a function `score(predictions, graph)` that scores held-out predictions.

```python
from lrn_evaluation import audit_checkpoint

report = audit_checkpoint(model, graph, predict=predict, score=score)
print(report)
```

For all three LRN measurements, run `python examples/custom_sheaf.py` and adapt its model and scoring functions. [Track parameter changes](docs/reuse.md#track-map-learning) · [Apply map interventions](docs/reuse.md#intervene-on-a-frozen-checkpoint) · [Compare retrained models](docs/reuse.md#compare-retrained-model-families)

## Benchmark your model on the official splits

In `my_model.py` at the repository root, define `make_model(in_channels, num_classes)`. Return a PyTorch module whose `forward(x, edge_index)` produces one row of class logits per node.

```bash
python -m pip install -e ".[benchmarks]"
python -m examples.benchmark_model --model my_model:make_model --dataset minesweeper
```

Use `--dataset` to select a benchmark and `--splits` to select split indices. The default runs all ten official splits and prints the per-split scores, mean and sample standard deviation. [Datasets and metrics](datasets/README.md)

## Reproduce the paper's results

Run each command from the repository root in the linked environment.

| Workflow | Command | Results |
| --- | --- | --- |
| [Main experiments](docs/core-audit.md#dnsd-environment) | `bash scripts/reproduce_primary.sh` | `outputs/summaries/` |
| [Texas transfer](docs/core-audit.md#directed-transfer-on-texas) | `bash scripts/reproduce_texas.sh` | `outputs/summaries/directed_snn_*.csv` |
| [Supplementary experiments](supplement/README.md) | `python -m supplement.reproduce all` after the main run | `runs/supplement/` |

[Training settings and seeds](docs/training-settings.md) · [Result files](docs/core-audit.md#reading-the-results)

## Citation and license

[arXiv citation](https://arxiv.org/abs/2607.25387) · [GitHub citation metadata](CITATION.cff) · [MIT license](LICENSE) · [Third-party sources and licenses](docs/third-party.md)

<details>
<summary>BibTeX</summary>

```bibtex
@misc{liu2026lrn,
  author        = {Liu, Yi},
  title         = {Learned, Relied Upon, or Necessary? Separating Checkpoint Dependence
                   from Task-Level Value in Sheaf {GNNs}},
  year          = {2026},
  eprint        = {2607.25387},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2607.25387},
  url           = {https://arxiv.org/abs/2607.25387}
}
```

</details>
