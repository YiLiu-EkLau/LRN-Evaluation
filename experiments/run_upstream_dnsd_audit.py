"""Transport-use audit on the upstream DNSD implementation.

The upstream repository is imported without modifying its propagation code.
This adapter only replaces restriction builders, applies map interventions,
and adds an explicitly reported parameter-budget node adapter.
"""
from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from lrn_evaluation.checkpoint import node_score

from audit_utils.results import check_protocol, keep_records, model_source_digest
from lrn_evaluation._dnsd import AuditedSheaf, BudgetAdapter, fixed_permutation
from lrn_evaluation.benchmarks import _load_pyg_split as load_data


TRAIN_FIELDS = [
    "dataset", "split", "seed", "protocol", "architecture",
    "depth", "model", "metric", "lr", "wd", "val_score", "test_score", "active_params",
    "map_params", "adapter_params", "parameter_move_rms", "map_identity_mean",
    "map_identity_p95", "epochs_run", "train_seconds", "status", "error",
]
INTERVENTION_FIELDS = [
    "dataset", "split", "seed", "protocol", "architecture",
    "depth", "model", "metric", "lr", "wd", "intervention", "score", "loss", "score_drop",
    "loss_increase", "flip_rate", "logit_l2", "status", "error",
]


def append_csv(path, row, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fresh = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if fresh:
            writer.writeheader()
        writer.writerow(row)


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


class IdentityBuilder(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d

    def forward(self, x, edge_index):
        return torch.eye(self.d, device=x.device, dtype=x.dtype).expand(
            edge_index.size(1), self.d, self.d)


class ScalarBuilder(nn.Module):
    def __init__(self, hidden_dim, d):
        super().__init__()
        self.d = d
        self.lin = nn.Linear(2 * hidden_dim, 1)

    def forward(self, x, edge_index):
        row, col = edge_index
        value = torch.tanh(self.lin(torch.cat([x[row], x[col]], dim=-1)))
        eye = torch.eye(self.d, device=x.device, dtype=x.dtype)
        return value[..., None] * eye


class LayerSharedBuilder(nn.Module):
    """One trainable full incidence map shared by every edge in a layer."""

    def __init__(self, d):
        super().__init__()
        self.map = nn.Parameter(torch.eye(d))

    def forward(self, x, edge_index):
        return self.map.to(dtype=x.dtype).expand(edge_index.size(1), -1, -1)


def metric_for(data, requested):
    if requested != "auto":
        return requested
    return "roc_auc" if int(data.y.max()) + 1 == 2 else "accuracy"


@torch.no_grad()
def evaluate(model, data, mask, metric, mode=None, samples=1):
    model.eval()
    logits = torch.stack([
        model(data.x, data.edge_index, map_mode=mode) for _ in range(samples)
    ]).mean(0)
    labels = data.y[mask]
    selected = logits[mask]
    loss = float(F.cross_entropy(selected, labels))
    if metric == "accuracy":
        score = float(selected.argmax(-1).eq(labels).float().mean())
    else:
        score = node_score(logits, data.y, mask, metric)
    return logits, score, loss


def train_one(model, data, metric, lr, wd, epochs, patience, seed,
              stochastic_eval_samples=1):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=20)
    best, state, stale, epochs_run = -float("inf"), None, 0, 0
    for epoch in range(epochs):
        epochs_run = epoch + 1
        model.train(); optimizer.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        _, val, _ = evaluate(
            model, data, data.val_mask, metric,
            samples=stochastic_eval_samples)
        scheduler.step(val)
        if val > best:
            best = val
            state = {key: value.detach().clone()
                     for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    if state is not None:
        model.load_state_dict(state)
    _, test, _ = evaluate(
        model, data, data.test_mask, metric,
        samples=stochastic_eval_samples)
    return best, test, epochs_run


def common_state(base):
    prefixes = ("lin_in.", "lin_out.", "convs.", "norms.")
    return {key: value.detach().clone() for key, value in base.state_dict().items()
            if key.startswith(prefixes)}


def load_common(base, state):
    own = base.state_dict()
    for key, value in state.items():
        if key in own and own[key].shape == value.shape:
            own[key].copy_(value)


def replace_builders(base, architecture, family):
    d, width, layers = base.num_stalks, base.hidden_dim, base.num_layers
    if family in {"identity", "capacity", "capacity_full"}:
        factory = lambda: IdentityBuilder(d)
    elif family == "scalar":
        factory = lambda: ScalarBuilder(width, d)
    elif family in {"layer_shared_full", "layer_shared_capacity"}:
        factory = lambda: LayerSharedBuilder(d)
    else:
        return
    if architecture == "nsd":
        base.builders = nn.ModuleList([factory() for _ in range(layers)])
    else:
        base.source_builders = nn.ModuleList([factory() for _ in range(layers)])
        base.target_builders = nn.ModuleList([factory() for _ in range(layers)])


def builder_parameters(base, architecture):
    modules = (base.builders if architecture == "nsd" else
               list(base.source_builders) + list(base.target_builders))
    return [parameter for module in modules for parameter in module.parameters()]


def make_model(upstream, architecture, family, input_dim, output_dim, depth,
               seed, shared):
    torch.manual_seed(seed)
    native_family = "full" if family in {
        "full", "shuffled_full", "resampled_full",
        "layer_shared_full", "layer_shared_capacity"} else "diag"
    name = f"{architecture}_{native_family}"
    flags = ({"adj": True, "odd": True, "gate": True}
             if architecture == "dnsd" else {})
    base = upstream.create_model(
        name, input_dim=input_dim, hidden_dim=64, output_dim=output_dim,
        num_stalks=8, num_layers=depth, **flags)
    load_common(base, shared)
    replace_builders(base, architecture, family)
    if family in {"shuffled_diagonal", "shuffled_full"}:
        train_mode = "shuffle"
    elif family == "resampled_full":
        train_mode = "resample"
    else:
        train_mode = "native"
    if family in {"identity", "capacity", "capacity_full"}:
        train_mode = "identity"
    # Diagonal-map budget in the same official architecture.
    map_output = 64 if family in {
        "capacity_full", "layer_shared_capacity"} else 8
    map_budget = depth * (2 * 64 + 1) * map_output
    if architecture == "dnsd":
        map_budget *= 2
    if family == "layer_shared_capacity":
        stalk_dim = base.num_stalks
        shared_per_layer = stalk_dim * stalk_dim * (
            2 if architecture == "dnsd" else 1)
        adapter_budget = max(0, map_budget // depth - shared_per_layer)
    else:
        adapter_budget = (map_budget // depth
                          if family in {"capacity", "capacity_full"} else 0)
    return AuditedSheaf(base, architecture, train_mode, adapter_budget, seed)


def edge_transport_matrix(row_map, col_map):
    """DNSD sends a column node's features through its map, then the row node's adjoint."""
    return torch.bmm(row_map.transpose(1, 2), col_map)


def map_statistics(model):
    distances = []
    for source, target in model.last_maps:
        eye = torch.eye(source.size(-1), device=source.device, dtype=source.dtype)
        action = edge_transport_matrix(source, target)
        distances.append((action - eye).flatten(1).norm(dim=1))
    values = torch.cat(distances)
    return float(values.mean()), float(torch.quantile(values, .95))


def parameter_vector(model):
    params = builder_parameters(model.base, model.architecture)
    return torch.cat([p.detach().flatten().cpu() for p in params]) if params else torch.empty(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=["roman-empire", "minesweeper"])
    ap.add_argument("--architectures", nargs="+", choices=["nsd", "dnsd"], default=["nsd", "dnsd"])
    ap.add_argument("--models", nargs="+", choices=[
        "identity", "scalar", "diagonal", "full", "capacity",
        "capacity_full", "shuffled_diagonal", "shuffled_full",
        "resampled_full", "layer_shared_full", "layer_shared_capacity",
    ], default=["identity", "scalar", "diagonal", "capacity", "shuffled_diagonal"])
    ap.add_argument("--depths", nargs="+", type=int, default=[8])
    ap.add_argument("--protocol", choices=["anchor", "paired"], default="paired")
    ap.add_argument("--replicates", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--patience", type=int, default=100)
    ap.add_argument("--lr", type=float, default=.01)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--metric", choices=["auto", "accuracy", "roc_auc"], default="auto")
    ap.add_argument("--stochastic-eval-samples", type=int, default=8)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--out-dir", default="results/upstream_dnsd_audit")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, os.path.abspath(args.upstream_root))
    import models as upstream

    train_path = os.path.join(args.out_dir, "train_raw.csv")
    int_path = os.path.join(args.out_dir, "intervention_raw.csv")
    check_protocol(os.path.join(args.out_dir, "protocol.json"), {
        "experiment": "dnsd_grid", "epochs": args.epochs, "patience": args.patience,
        "stochastic_eval_samples": args.stochastic_eval_samples,
        "data_root": os.path.realpath(args.data_root),
        "upstream_models_sha256": model_source_digest(args.upstream_root),
        "binary_score": "logit_margin",
    }, [train_path, int_path])
    done = set()
    if args.resume:
        def run_key(row):
            return (row["dataset"], int(row["split"]), int(row["seed"]),
                    row["architecture"], int(row["depth"]), row["model"], row["metric"],
                    float(row["lr"]), float(row["wd"]), row["protocol"])

        keep_records(train_path, lambda row: row.get("status") == "ok")
        done = {run_key(row) for row in read_csv(train_path)}
        keep_records(int_path, lambda row: run_key(row) in done)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    for dataset in args.datasets:
        for replicate in range(args.replicates):
            split = 0 if args.protocol == "anchor" else replicate
            seed = replicate
            data = load_data(dataset, args.data_root, split).to(device)
            metric = metric_for(data, args.metric)
            for architecture in args.architectures:
                for depth in args.depths:
                    torch.manual_seed(seed)
                    template = upstream.create_model(
                        f"{architecture}_diag", input_dim=data.x.size(1),
                        hidden_dim=64, output_dim=int(data.y.max()) + 1,
                        num_stalks=8, num_layers=depth,
                        **({"adj": True, "odd": True, "gate": True}
                           if architecture == "dnsd" else {}))
                    shared = common_state(template)
                    for family in args.models:
                        key = (dataset, split, seed, architecture, depth, family, metric,
                               args.lr, args.wd, args.protocol)
                        if key in done:
                            continue
                        started = time.time()
                        print(f"[{dataset}] split={split} seed={seed} {architecture} L={depth} {family}", flush=True)
                        try:
                            model = make_model(
                                upstream, architecture, family, data.x.size(1),
                                int(data.y.max()) + 1, depth, seed, shared).to(device)
                            initial = parameter_vector(model)
                            eval_samples = (args.stochastic_eval_samples
                                            if family == "resampled_full" else 1)
                            val, test, epochs_run = train_one(
                                model, data, metric, args.lr, args.wd,
                                args.epochs, args.patience, seed, eval_samples)
                            native_logits, native_score, native_loss = evaluate(
                                model, data, data.test_mask, metric,
                                samples=eval_samples)
                            map_mean = map_p95 = ""
                            if family not in {"identity", "capacity", "capacity_full"}:
                                map_mean, map_p95 = map_statistics(model)
                            final = parameter_vector(model)
                            move = (float((final - initial).pow(2).mean().sqrt())
                                    if initial.numel() else 0.0)
                            active = sum(p.numel() for p in model.parameters() if p.requires_grad)
                            map_params = sum(p.numel() for p in builder_parameters(model.base, architecture) if p.requires_grad)
                            adapter_params = (sum(p.numel() for p in model.adapters.parameters())
                                              if model.adapters is not None else 0)
                            common = {
                                "dataset": dataset, "split": split, "seed": seed,
                                "protocol": args.protocol,
                                "architecture": architecture, "depth": depth,
                                "model": family, "metric": metric,
                                "lr": args.lr, "wd": args.wd,
                            }
                            train_record = {
                                **common, "val_score": val, "test_score": native_score,
                                "active_params": active, "map_params": map_params,
                                "adapter_params": adapter_params,
                                "parameter_move_rms": move,
                                "map_identity_mean": map_mean, "map_identity_p95": map_p95,
                                "epochs_run": epochs_run,
                                "train_seconds": time.time() - started,
                                "status": "ok", "error": "",
                            }
                            if family in {"scalar", "diagonal", "full"}:
                                for intervention in ("native", "identity", "shuffle", "mean"):
                                    logits, score, loss = evaluate(
                                        model, data, data.test_mask, metric, intervention)
                                    mask = data.test_mask
                                    append_csv(int_path, {
                                        **common, "intervention": intervention,
                                        "score": score, "loss": loss,
                                        "score_drop": native_score - score,
                                        "loss_increase": loss - native_loss,
                                        "flip_rate": float(native_logits[mask].argmax(-1).ne(
                                            logits[mask].argmax(-1)).float().mean()),
                                        "logit_l2": float((native_logits[mask] - logits[mask]).norm(
                                            dim=1).mean()), "status": "ok", "error": "",
                                    }, INTERVENTION_FIELDS)
                            append_csv(train_path, train_record, TRAIN_FIELDS)
                            print(f"  val={val:.4f} test={native_score:.4f} epochs={epochs_run} time={time.time()-started:.1f}s", flush=True)
                        except Exception as exc:
                            append_csv(train_path, {
                                "dataset": dataset, "split": split, "seed": seed,
                                "protocol": args.protocol,
                                "architecture": architecture, "depth": depth,
                                "model": family, "metric": metric, "status": "failed",
                                "error": f"{type(exc).__name__}: {exc}",
                            }, TRAIN_FIELDS)
                            raise


if __name__ == "__main__":
    main()
