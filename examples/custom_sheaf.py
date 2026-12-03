"""Run all three LRN comparisons on a small custom sheaf GNN."""
import argparse
from copy import deepcopy
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from lrn_evaluation import (
    audit_checkpoint, intervene_maps, load_benchmark, map_movement, map_snapshot,
    node_score, run_matched_retraining, summarize_pairs,
)


def toy_graph(split):
    generator = torch.Generator().manual_seed(17)
    x = torch.randn(96, 4, generator=generator)
    nodes = torch.arange(len(x))
    edge_index = torch.stack([nodes.repeat(2), torch.cat([nodes.roll(1), nodes.roll(-1)])])
    y = (x[:, 0] + x[:, 1].roll(1) > 0).long()
    order = torch.randperm(len(x), generator=torch.Generator().manual_seed(split))
    masks = []
    for idx in (order[:48], order[48:72], order[72:]):
        mask = torch.zeros(len(x), dtype=torch.bool)
        mask[idx] = True
        masks.append(mask)
    return SimpleNamespace(x=x, edge_index=edge_index, y=y,
                           train_mask=masks[0], val_mask=masks[1], test_mask=masks[2])


class ScalarSheaf(nn.Module):
    """One message-passing layer with a pair of scalar restriction maps per edge."""

    def __init__(self, features, classes, family):
        super().__init__()
        self.encoder = nn.Linear(features, 8)
        self.classifier = nn.Linear(8, classes)
        self.family = family
        if family == "full":
            self.maps = nn.Linear(16, 2)
        elif family == "shared":
            self.maps = nn.Parameter(torch.ones(2))
        else:
            raise ValueError(f"Unknown family: {family}")

    def forward(self, graph, mode="native"):
        h = self.encoder(graph.x).tanh()
        sender, receiver = graph.edge_index
        if self.family == "full":
            pair = 1 + self.maps(torch.cat([h[sender], h[receiver]], dim=-1)).tanh()
        else:
            pair = self.maps.expand(sender.numel(), 2)
        source, target = pair.unbind(dim=-1)
        permutation = None
        if mode == "shuffle":
            rng = torch.Generator(device=sender.device).manual_seed(1009)
            permutation = torch.randperm(sender.numel(), generator=rng, device=sender.device)
        source, target = intervene_maps(source, target, mode, permutation=permutation)
        messages = (target * source).view(-1, 1) * h[sender]
        total = torch.zeros_like(h).index_add_(0, receiver, messages)
        degree = receiver.bincount(minlength=len(h)).clamp(min=1).unsqueeze(-1)
        return self.classifier(h + total / degree)


def train(graph, seed, family, config, metric, epochs):
    torch.manual_seed(seed)
    model = ScalarSheaf(graph.x.size(1), int(graph.y.max()) + 1, family)
    initial = map_snapshot(model.maps.named_parameters()) if family == "full" else None
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    best_score = -float("inf")
    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(graph)
        F.cross_entropy(logits[graph.train_mask], graph.y[graph.train_mask]).backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = node_score(model(graph), graph.y, graph.val_mask, metric)
        if validation > best_score:
            best_score = validation
            best_state = deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, initial, best_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="toy", choices=(
        "toy", "roman-empire", "amazon-ratings", "minesweeper", "questions", "tolokers"))
    parser.add_argument("--data-root", default="datasets/benchmarks")
    parser.add_argument("--splits", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive.")
    torch.set_num_threads(1)
    graphs = {s: (toy_graph(s) if args.dataset == "toy" else
                  load_benchmark(args.dataset, split=s, root=args.data_root)) for s in args.splits}
    metric = "roc_auc" if args.dataset in ("minesweeper", "questions", "tolokers") else "accuracy"
    first = args.splits[0]
    graph = graphs[first]
    candidates = [{"lr": 0.01}, {"lr": 0.03}]

    # Evaluate one fitted checkpoint using the model's own propagation.
    model, initial, _ = train(graph, first, "full", candidates[0], metric, args.epochs)
    print("Learned | RMS movement of map parameters")
    print(map_movement(initial, map_snapshot(model.maps.named_parameters())))
    print("Relied Upon | native score and intervention drops")
    report = audit_checkpoint(model, graph,
                              predict=lambda m, g, mode: m(g, mode),
                              score=lambda logits, g: node_score(logits, g.y, g.test_mask, metric))
    print(report.to_string(index=False))

    # Each family gets the same split, seed, optimization budget and tuning grid.
    def fit_score(dataset, split, seed, family, config):
        g = graphs[split]
        fitted, _, validation = train(g, seed, family, config, metric, args.epochs)

        @torch.no_grad()
        def test_score():
            return node_score(fitted(g), g.y, g.test_mask, metric)

        return validation, test_score

    records = run_matched_retraining(
        dataset=args.dataset, split_seeds=[(s, s) for s in args.splits],
        families=["full", "shared"], candidates=candidates, fit_score=fit_score,
    )
    print("Necessary | full minus shared after matched retraining")
    print(summarize_pairs(records).to_string(index=False))


if __name__ == "__main__":
    main()
