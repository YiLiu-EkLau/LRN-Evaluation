# Benchmark inputs

The paper uses five heterophilous graph benchmarks for its primary audit and WebKB Texas for directed transfer. [Dataset credits and licenses](../docs/third-party.md#graph-data)

| Dataset | Metric | Source |
| --- | --- | --- |
| Roman-Empire and Amazon-Ratings | Accuracy | [Heterophilous graph benchmarks](https://github.com/yandex-research/heterophilous-graphs) |
| Questions, Tolokers and Minesweeper | AUROC | [Heterophilous graph benchmarks](https://github.com/yandex-research/heterophilous-graphs) |
| WebKB Texas | Accuracy | [WebKB](https://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-20/www/data/) · [Geom-GCN](https://github.com/bingzhewei/geom-gcn) · [Directed SNN graph and splits](https://github.com/hakanaktas0/DSNN) |

## Five main benchmarks

From the repository root, fetch the five graphs into `datasets/benchmarks/`. Each file contains node features, labels, edges and ten train/validation/test splits. The downloader uses the source URLs pinned in the [manifest](../lrn_evaluation/benchmark_sources.json) and verifies the SHA-256 of each file.

```bash
python datasets/benchmarks.py fetch
```

Add `--datasets minesweeper` to fetch a single graph. Use `python datasets/benchmarks.py verify` to check an existing cache. For a custom cache, pass its path as `--data-root` to both the downloader and the training module.

## Texas transfer

Set `DSNN_ROOT` to the pinned Directed SNN checkout as described in the [Texas setup](../docs/core-audit.md#directed-transfer-on-texas). The Texas training launcher fetches the two WebKB input tables and the ten split masks. To fetch just these files, run

```bash
python datasets/benchmarks.py fetch --datasets texas --dsnn-root "$DSNN_ROOT"
```
