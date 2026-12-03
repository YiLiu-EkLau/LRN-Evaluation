# Third-party sources and licenses

## Model implementations

The paper's training scripts import the following model implementations from the indicated revisions. The benchmark example uses PyTorch Geometric (PyG) for its two-layer GCN.

| Experiment | Upstream implementation | Upstream code license |
| --- | --- | --- |
| Deep Neural Sheaf Diffusion (DNSD) and its Neural Sheaf Diffusion (NSD) baseline | Bourgerie, Girdzijauskas and Fodor, [Deep Neural Sheaf Diffusion](https://arxiv.org/abs/2605.19021), [revision `09e0312`](https://github.com/remibourgerie/deep-neural-sheaf-diffusion/tree/09e03121bc28c3e38deae650cafe1eb23ff7043e). The NSD architecture is due to Bodnar et al., [Neural Sheaf Diffusion](https://arxiv.org/abs/2202.04579). | No license stated in the pinned revision. |
| Directed Sheaf Neural Network (DSNN) on Texas | Fiorini et al., [Sheaves Reloaded](https://arxiv.org/abs/2506.02842), [revision `254a664`](https://github.com/hakanaktas0/DSNN/tree/254a6646618b4df54dab63a48015e280f7223140) | [Apache-2.0](https://github.com/hakanaktas0/DSNN/blob/254a6646618b4df54dab63a48015e280f7223140/LICENSE) |
| GCN example and graph loader | Fey and Lenssen, [PyTorch Geometric](https://arxiv.org/abs/1903.02428). The paper's DNSD environment uses PyG 2.6.1. | [MIT](https://github.com/pyg-team/pytorch_geometric/blob/2.6.1/LICENSE) |

## Graph data

Platonov et al. published the five primary benchmarks with ten splits per graph. The downloader retrieves their processed arrays from Yandex Research's repository at revision `a431395`. The repository carries the MIT license. The table identifies the underlying data and the terms stated by their respective sources. [Benchmark paper](https://arxiv.org/abs/2302.11640) · [Pinned benchmark release](https://github.com/yandex-research/heterophilous-graphs/tree/a431395582e929d88271309716bea4fe24ce6318) · [Repository license](https://github.com/yandex-research/heterophilous-graphs/blob/a431395582e929d88271309716bea4fe24ce6318/LICENCE.txt)

| Dataset | Original material and terms |
| --- | --- |
| Roman-Empire | Platonov et al. constructed a word-dependency graph from the English Wikipedia contributors' “Roman Empire” article in the March 2022 dump. The source snapshot lists CC BY-SA 3.0 and GFDL for most text. [Wikipedia dump and licensing](https://huggingface.co/datasets/legacy-datasets/wikipedia#licensing-information) |
| Amazon-Ratings | Platonov et al. used the Amazon co-purchase network and product metadata. SNAP credits Leskovec, Adamic and Huberman. Its distribution page gives the citation and does not specify a dataset license. [SNAP dataset](https://snap.stanford.edu/data/amazon-meta.html) |
| Questions | Platonov et al. constructed the graph from Yandex Q user interactions. The benchmark publisher identifies Yandex Q as the source and gives no separate license for the interaction records. [Benchmark release](https://github.com/yandex-research/heterophilous-graphs/tree/a431395582e929d88271309716bea4fe24ce6318) |
| Tolokers | Likhobaba, Pavlichenko and Ustalov released the underlying Toloker Graph under CC BY 4.0. [Original dataset and license](https://huggingface.co/datasets/toloka/TolokerGraph) |
| Minesweeper | Platonov et al. generated this synthetic grid, node features and mine labels. The processed graph is part of the MIT-licensed benchmark repository above. |
| WebKB Texas | The directed transfer experiment uses the WebKB collection (Craven et al.) with the Geom-GCN preprocessing and splits (Pei et al.), as distributed in the DSNN revision above. The original collection page and the Geom-GCN data statement give no separate Texas dataset license. [WebKB](https://www.cs.cmu.edu/afs/cs.cmu.edu/project/theo-20/www/data/) · [Geom-GCN data statement](https://github.com/bingzhewei/geom-gcn#statement-of-data-source) |

The released features for Roman-Empire, Amazon-Ratings and Questions use pretrained fastText vectors. Grave et al. released these vectors under CC BY-SA 3.0. [Word vectors and license](https://fasttext.cc/docs/en/crawl-vectors.html#license)

The download manifest records the source URL, revision in the URL, file size and SHA-256 digest of each graph or split file used by the launchers. [Download manifest](../lrn_evaluation/benchmark_sources.json)
