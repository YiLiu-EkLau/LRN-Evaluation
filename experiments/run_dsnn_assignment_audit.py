"""Assignment audit for the official ICLR 2026 DSNN implementation.

The official BundleSheaf model and training hyperparameters are retained. This
adapter changes only the assignment of paired incidence maps (and their scalar
edge weights) before the official Laplacian builder is called.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_undirected

from audit_utils.results import check_protocol


FIELDS = [
    "dataset", "split", "seed", "mode", "metric",
    "val_score", "test_score", "epochs_run", "train_seconds", "status",
    "error",
]


def append_csv(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fresh = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        if fresh:
            writer.writeheader()
        writer.writerow(row)


def completed(path):
    if not os.path.exists(path):
        return set()
    with open(path, newline="", encoding="utf-8") as handle:
        return {(int(row["split"]), row["mode"])
                for row in csv.DictReader(handle) if row["status"] == "ok"}


class AssignmentBuilder(nn.Module):
    """Reassign complete source/target incidence pairs between edges."""

    def __init__(self, original, mode, seed):
        super().__init__()
        self.original = original
        self.mode = mode
        self.seed = seed
        self._fixed = {}
        self._generators = {}

    def _permutation(self, count, device):
        key = (device.type, device.index, count)
        if self.mode == "fixed":
            if key not in self._fixed:
                generator = torch.Generator(device=device)
                generator.manual_seed(self.seed + 7919)
                self._fixed[key] = torch.randperm(
                    count, generator=generator, device=device)
            return self._fixed[key]
        if self.mode == "resampled":
            if key not in self._generators:
                generator = torch.Generator(device=device)
                generator.manual_seed(self.seed + 104729)
                self._generators[key] = generator
            return torch.randperm(
                count, generator=self._generators[key], device=device)
        return None

    def _reassign(self, values, permutation):
        if values is None or permutation is None:
            return values
        left_idx, right_idx = self.original.left_right_idx
        reassigned = values.clone()
        reassigned[left_idx] = values[left_idx][permutation]
        reassigned[right_idx] = values[right_idx][permutation]
        return reassigned

    def forward(self, maps, edge_weights=None):
        left_idx, _ = self.original.left_right_idx
        permutation = self._permutation(left_idx.numel(), maps.device)
        maps = self._reassign(maps, permutation)
        edge_weights = self._reassign(edge_weights, permutation)
        if edge_weights is None:
            return self.original(maps)
        return self.original(maps, edge_weights)


def evaluate(model, data, samples):
    model.eval()
    with torch.no_grad():
        outputs = torch.stack([model(data.x) for _ in range(samples)])
        log_probs = torch.logsumexp(outputs, dim=0) - math.log(samples)
        val_loss = float(F.nll_loss(log_probs[data.val_mask], data.y[data.val_mask]))
        val_score = float(log_probs[data.val_mask].argmax(-1).eq(
            data.y[data.val_mask]).float().mean())
        test_score = float(log_probs[data.test_mask].argmax(-1).eq(
            data.y[data.test_mask]).float().mean())
    return val_loss, val_score, test_score


def train(model, data, args, mode):
    sheaf, other = model.grouped_parameters()
    optimizer = torch.optim.Adam([
        {"params": sheaf, "weight_decay": args.sheaf_decay},
        {"params": other, "weight_decay": args.weight_decay},
    ], lr=args.lr)
    samples = args.stochastic_eval_samples if mode == "resampled" else 1
    best_loss, best_val, best_test = float("inf"), 0.0, 0.0
    best_state, stale, epochs_run = None, 0, 0
    for epoch in range(args.epochs):
        epochs_run = epoch + 1
        model.train()
        optimizer.zero_grad()
        output = model(data.x)
        loss = F.nll_loss(output[data.train_mask], data.y[data.train_mask].long())
        loss.backward()
        optimizer.step()
        val_loss, val_score, test_score = evaluate(model, data, samples)
        if val_loss < best_loss:
            best_loss, best_val, best_test = val_loss, val_score, test_score
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= args.early_stopping:
            break
    model.load_state_dict(best_state)
    _, best_val, best_test = evaluate(model, data, samples)
    return best_val, best_test, epochs_run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", required=True)
    parser.add_argument("--modes", nargs="+",
                        choices=("native", "fixed", "resampled"),
                        default=("native", "fixed", "resampled"))
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--early-stopping", type=int, default=200)
    parser.add_argument("--stochastic-eval-samples", type=int, default=8)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    cli = parser.parse_args()

    upstream_root = os.path.abspath(cli.upstream_root)
    cli.out_dir = os.path.abspath(cli.out_dir)
    output = os.path.join(cli.out_dir, "train_raw.csv")
    check_protocol(os.path.join(cli.out_dir, "protocol.json"), {
        "experiment": "dsnn_assignment", "epochs": cli.epochs, "early_stopping": cli.early_stopping,
        "stochastic_eval_samples": cli.stochastic_eval_samples, "upstream_root": upstream_root,
    }, [output])
    # The published get_fixed_splits reads splits/ relative to its working directory.
    os.chdir(upstream_root)
    sys.path.insert(0, upstream_root)
    from exp.parser import get_parser
    from models.disc_models import DiscreteBundleSheafDiffusion
    from utils.heterophilic import get_dataset, get_fixed_splits

    official = get_parser().parse_args([
        "--dataset=texas", "--d=3", "--layers=4", "--hidden_channels=20",
        "--left_weights=True", "--right_weights=True", "--lr=0.02",
        "--weight_decay=5e-3", "--input_dropout=0.0", "--dropout=0.7",
        "--use_act=True", "--model=BundleSheaf", "--normalised=True",
        "--sparse_learner=True", "--pred_task=node_classification",
    ])
    official.epochs = cli.epochs
    official.early_stopping = cli.early_stopping
    official.stochastic_eval_samples = cli.stochastic_eval_samples
    if official.sheaf_decay is None:
        official.sheaf_decay = official.weight_decay
    official.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = get_dataset("texas")
    official.graph_size = dataset[0].x.size(0)
    official.input_dim = dataset.num_features
    official.output_dim = dataset.num_classes
    done = completed(output) if cli.resume else set()

    for fold in range(cli.folds):
        data = get_fixed_splits(dataset[0].clone(), "texas", fold)
        data = data.to(official.device)
        edge_index = to_undirected(data.edge_index)
        for mode in cli.modes:
            if (fold, mode) in done:
                continue
            seed = fold
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            np.random.seed(seed)
            random.seed(seed)
            started = time.time()
            common = {
                "dataset": "texas", "split": fold, "seed": seed, "mode": mode,
                "metric": "accuracy",
            }
            try:
                model = DiscreteBundleSheafDiffusion(
                    edge_index, vars(official), directed_edge_index=data.edge_index)
                model.laplacian_builder = AssignmentBuilder(
                    model.laplacian_builder, mode, seed)
                model = model.to(official.device)
                val, test, epochs_run = train(model, data, official, mode)
                append_csv(output, {
                    **common, "val_score": val, "test_score": test,
                    "epochs_run": epochs_run,
                    "train_seconds": time.time() - started,
                    "status": "ok", "error": "",
                })
                print(f"split={fold} mode={mode} val={val:.4f} "
                      f"test={test:.4f} epochs={epochs_run}", flush=True)
            except Exception as exc:
                append_csv(output, {
                    **common, "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                raise


if __name__ == "__main__":
    main()
