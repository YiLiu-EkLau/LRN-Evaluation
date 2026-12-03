"""Benchmark a GNN on the paper's official node-classification splits."""
import argparse
import math
from copy import deepcopy
from importlib import import_module
from statistics import mean, stdev

import torch
from torch.nn import functional as F
from torch_geometric import seed_everything
from torch_geometric.nn import GCN

from lrn_evaluation import load_benchmark, node_score, run_matched_retraining
from lrn_evaluation.benchmarks import DATASETS, DEFAULT_CACHE


def make_gcn(in_channels, num_classes):
    return GCN(in_channels, hidden_channels=64, num_layers=2, out_channels=num_classes)


def fit_candidate(graph, factory, seed, lr, epochs, patience):
    seed_everything(seed)
    model = factory(graph.x.size(1), int(graph.y.max()) + 1).to(graph.x.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=20
    )

    @torch.no_grad()
    def score(mask):
        model.eval()
        logits = model(graph.x, graph.edge_index)
        return node_score(logits, graph.y, mask, graph.lrn_metric)

    best_val = -math.inf
    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(graph.x, graph.edge_index)
        loss = F.cross_entropy(logits[graph.train_mask], graph.y[graph.train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        val = score(graph.val_mask)
        scheduler.step(val)
        if val > best_val:
            best_val, best_epoch = val, epoch
            best_state = deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    return best_val, lambda: score(graph.test_mask)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS[:-1], default="minesweeper")
    parser.add_argument("--data-root", default=DEFAULT_CACHE)
    parser.add_argument("--model", metavar="MODULE:FACTORY",
                        help="Importable factory taking (in_channels, num_classes). Default: two-layer GCN.")
    parser.add_argument("--splits", nargs="+", type=int, choices=range(10), default=range(10))
    parser.add_argument("--learning-rates", nargs="+", type=float, default=[0.001, 0.003, 0.01, 0.03])
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.patience < 1:
        parser.error("--epochs and --patience must be positive")
    if len(set(args.splits)) != len(args.splits):
        parser.error("each split index must appear only once")
    if any(lr <= 0 or not math.isfinite(lr) for lr in args.learning_rates):
        parser.error("learning rates must be positive and finite")

    factory = make_gcn
    if args.model:
        module_name, _, name = args.model.partition(":")
        if not module_name or not name:
            parser.error("--model takes an importable module and factory, e.g. my_model:make_model")
        factory = getattr(import_module(module_name), name)

    scores = []
    candidates = [{"lr": lr} for lr in args.learning_rates]
    print("split  seed  selected_lr  validation  test")
    for split in args.splits:
        graph = load_benchmark(args.dataset, split=split, root=args.data_root).to(args.device)

        def fit_score(dataset, split_id, seed, family, config):
            return fit_candidate(graph, factory, seed, config["lr"], args.epochs, args.patience)

        selected = run_matched_retraining(
            dataset=args.dataset, split_seeds=[(split, split)], families=[args.model or "GCN"],
            candidates=candidates, fit_score=fit_score,
        ).iloc[0]
        scores.append(selected.test_score)
        print(f"{split:5} {split:5} {selected.config['lr']:12g} "
              f"{selected.val_score:11.5f} {selected.test_score:.5f}", flush=True)

    print(f"{args.dataset} test {graph.lrn_metric} | mean {mean(scores):.5f} over {len(scores)} split(s)")
    if len(scores) > 1:
        print(f"Sample SD {stdev(scores):.5f}")


if __name__ == "__main__":
    main()