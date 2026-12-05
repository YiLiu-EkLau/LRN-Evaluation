"""Decompose training and inference effects of continual map reassignment.

The runner retrains validation-selected native and resampled DNSD models,
saves checkpoints, separates train-only/test-only/train+test randomization,
and records Roman-Empire edge-action diagnostics.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from collections import defaultdict

import torch
import torch.nn.functional as F
from lrn_evaluation.checkpoint import node_score

from audit_utils.results import check_protocol, keep_records, model_source_digest

from experiments.run_upstream_dnsd_audit import (
    common_state,
    edge_transport_matrix,
    evaluate,
    load_data,
    make_model,
    metric_for,
    train_one,
)


DATASETS = (
    "roman-empire", "amazon-ratings", "questions", "tolokers", "minesweeper",
)
TRAIN_FIELDS = [
    "dataset", "split", "seed", "train_family", "lr",
    "metric", "val_score", "test_score", "epochs_run", "train_seconds",
    "checkpoint", "status", "error",
]
EVAL_FIELDS = [
    "dataset", "split", "seed", "train_family", "lr", "metric",
    "eval_assignment", "aggregation", "k", "score", "assignment_score_std",
]
MAP_FIELDS = [
    "dataset", "split", "seed", "layer", "num_edges",
    "normalized_dispersion", "effective_rank", "class_pair_variance_fraction",
    "feature_cosine_correlation", "degree_correlation",
]
STRATUM_FIELDS = [
    "dataset", "split", "seed", "stratum", "num_edges", "score", "score_drop",
]


def read_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def append_csv(path, row, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fresh = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if fresh:
            writer.writeheader()
        writer.writerow(row)


def selected_lr(selection_grid, dataset, split, family, selected_rates=None):
    if selected_rates is not None:
        records = [row for row in read_csv(selected_rates)
                   if row["dataset"] == dataset and row["model"] == family
                   and int(row["split"]) == split and int(row["seed"]) == split]
        if len(records) != 1:
            raise ValueError(f"expected one selected rate for {dataset}/{split}/{family}, found {len(records)}")
        return float(records[0]["lr"])
    rows = read_csv(selection_grid)
    candidates = [
        row for row in rows
        if row.get("status") == "ok"
        and row.get("architecture") == "dnsd"
        and row.get("dataset") == dataset
        and row.get("model") == family
        and int(row["split"]) == split
        and int(row["seed"]) == split
    ]
    if len(candidates) != 4:
        raise RuntimeError(
            f"expected four LR rows for {dataset}/{split}/{family}, "
            f"found {len(candidates)}")
    return float(max(candidates, key=lambda row: float(row["val_score"]))["lr"])


@torch.no_grad()
def stochastic_evaluation(model, data, metric, mode, draws, ks):
    model.eval()
    draws_for_ensemble = []
    scores = []
    for _ in range(draws):
        logits = model(data.x, data.edge_index, map_mode=mode)
        scores.append(node_score(logits, data.y, data.test_mask, metric))
        if metric == "roc_auc":
            draws_for_ensemble.append(logits.double().log_softmax(-1))
        else:
            draws_for_ensemble.append(logits.softmax(-1))
    stacked = torch.stack(draws_for_ensemble)
    mean_score = sum(scores) / len(scores)
    std = math.sqrt(sum((value - mean_score) ** 2 for value in scores) /
                    (len(scores) - 1)) if len(scores) > 1 else 0.0
    output = [("single_expectation", draws, mean_score, std)]
    for k in ks:
        # Both sums have the same draw count: their log difference is the
        # log-odds of the mean probabilities, including in saturated tails.
        ensemble = (stacked[:k].logsumexp(0) if metric == "roc_auc"
                    else stacked[:k].mean(0))
        output.append(("probability_ensemble", k, node_score(
            ensemble, data.y, data.test_mask, metric), std))
    return output


def pearson(left, right):
    left = left.float()
    right = right.float()
    left = left - left.mean()
    right = right - right.mean()
    denom = left.norm() * right.norm()
    return float((left @ right / denom).item()) if denom > 0 else 0.0


@torch.no_grad()
def map_diagnostics(model, data, sample_edges):
    model.eval()
    model(data.x, data.edge_index, map_mode="native")
    row, col = data.edge_index
    classes = int(data.y.max()) + 1
    pair_id = data.y[row] * classes + data.y[col]
    degree = torch.bincount(
        torch.cat([row, col]), minlength=data.x.size(0)).float()
    degree_pair = (degree[row] + degree[col]).log1p()
    generator = torch.Generator(device=row.device)
    generator.manual_seed(1729)
    count = min(sample_edges, row.numel())
    subset = torch.randperm(
        row.numel(), generator=generator, device=row.device)[:count]
    feature = F.normalize(data.x.float(), dim=1)
    feature_cosine = (feature[row[subset]] * feature[col[subset]]).sum(-1)
    records = []
    for layer, (source, target) in enumerate(model.last_maps):
        action = edge_transport_matrix(source, target).flatten(1).float()
        mean = action.mean(0, keepdim=True)
        centered = action - mean
        total = centered.square().sum()
        dispersion = torch.sqrt(
            total / action.square().sum().clamp_min(1e-12))
        covariance = centered.T @ centered / max(1, centered.size(0) - 1)
        eigenvalues = torch.linalg.eigvalsh(covariance).clamp_min(0)
        weights = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
        effective_rank = torch.exp(
            -(weights * weights.clamp_min(1e-12).log()).sum())
        between = action.new_zeros(())
        for group in pair_id.unique():
            mask = pair_id == group
            group_mean = action[mask].mean(0, keepdim=True)
            between += mask.sum() * (group_mean - mean).square().sum()
        records.append({
            "layer": layer,
            "num_edges": action.size(0),
            "normalized_dispersion": float(dispersion),
            "effective_rank": float(effective_rank),
            "class_pair_variance_fraction": float(
                between / total.clamp_min(1e-12)),
            "feature_cosine_correlation": pearson(
                action[subset].sub(mean).norm(dim=1), feature_cosine),
            "degree_correlation": pearson(
                action[subset].sub(mean).norm(dim=1), degree_pair[subset]),
        })
    return records


@torch.no_grad()
def roman_strata(model, data, metric, native_score):
    row, col = data.edge_index
    feature = F.normalize(data.x.float(), dim=1)
    cosine = (feature[row] * feature[col]).sum(-1)
    median = cosine.median()
    strata = {
        "same_label": data.y[row] == data.y[col],
        "different_label": data.y[row] != data.y[col],
        "low_feature_cosine": cosine <= median,
        "high_feature_cosine": cosine > median,
    }
    output = []
    for name, mask in strata.items():
        model.intervention_edge_mask = mask
        _, score, _ = evaluate(
            model, data, data.test_mask, metric, mode="mean_mask")
        output.append({
            "stratum": name, "num_edges": int(mask.sum()),
            "score": score, "score_drop": native_score - score,
        })
    model.intervention_edge_mask = None
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream-root", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--selection-grid", default="results/raw/model_selection_grid.csv")
    selection.add_argument("--selected-rates", help="Use the published split-wise winning rates CSV")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--families", nargs="+",
                        choices=("full", "resampled_full"),
                        default=("full", "resampled_full"))
    parser.add_argument("--splits", type=int, default=10)
    parser.add_argument("--split-indices", nargs="+", type=int)
    parser.add_argument("--optimization-seeds", nargs="+", type=int)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--wd", type=float, default=5e-4)
    parser.add_argument("--eval-draws", type=int, default=16)
    parser.add_argument("--eval-ks", nargs="+", type=int,
                        default=(1, 2, 4, 8, 16))
    parser.add_argument("--stochastic-val-samples", type=int, default=8)
    parser.add_argument("--sample-edges", type=int, default=20000)
    parser.add_argument("--mechanism-dataset", default="roman-empire")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, os.path.abspath(args.upstream_root))
    import models as upstream

    train_path = os.path.join(args.out_dir, "train_raw.csv")
    eval_path = os.path.join(args.out_dir, "evaluation_raw.csv")
    map_path = os.path.join(args.out_dir, "map_diagnostics_raw.csv")
    stratum_path = os.path.join(args.out_dir, "roman_strata_raw.csv")
    checkpoint_root = os.path.join(args.out_dir, "checkpoints")
    check_protocol(os.path.join(args.out_dir, "protocol.json"), {
        "experiment": "resampling_decomposition", "epochs": args.epochs,
        "patience": args.patience, "wd": args.wd, "eval_draws": args.eval_draws,
        "eval_ks": sorted(set(args.eval_ks)), "stochastic_val_samples": args.stochastic_val_samples,
        "sample_edges": args.sample_edges, "mechanism_dataset": args.mechanism_dataset,
        "data_root": os.path.realpath(args.data_root),
        "upstream_models_sha256": model_source_digest(args.upstream_root),
        "binary_score": "logit_margin",
    }, [train_path, eval_path, map_path, stratum_path])
    previous_rates = {(row["dataset"], int(row["split"]), row["train_family"]): float(row["lr"])
                      for row in read_csv(train_path) if row.get("status") == "ok"}
    rates = {}
    for dataset in args.datasets:
        for split in (args.split_indices if args.split_indices is not None else range(args.splits)):
            for family in args.families:
                rate_key = (dataset, split, family)
                rate = selected_lr(args.selection_grid, *rate_key, args.selected_rates)
                if rate_key in previous_rates and previous_rates[rate_key] != rate:
                    raise ValueError(f"Selected learning rate changed for {rate_key}. Use a new output directory.")
                rates[rate_key] = rate
    completed = set()
    if args.resume:
        def run_key(row):
            return (row["dataset"], int(row["split"]), int(row["seed"]),
                    row.get("train_family", "full"))

        keep_records(train_path, lambda row: row.get("status") == "ok"
                     and os.path.isfile(row["checkpoint"]))
        completed = {run_key(row) for row in read_csv(train_path)}
        for path in (eval_path, map_path, stratum_path):
            keep_records(path, lambda row: run_key(row) in completed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for dataset in args.datasets:
        split_indices = (args.split_indices if args.split_indices is not None
                         else range(args.splits))
        for split in split_indices:
            data = load_data(dataset, args.data_root, split).to(device)
            metric = metric_for(data, "auto")
            seeds = (args.optimization_seeds
                     if args.optimization_seeds is not None else (split,))
            for seed in seeds:
                for family in args.families:
                    key = (dataset, split, seed, family)
                    if key in completed:
                        continue
                    lr = rates[dataset, split, family]
                    torch.manual_seed(seed)
                    template = upstream.create_model(
                        "dnsd_diag", input_dim=data.x.size(1), hidden_dim=64,
                        output_dim=int(data.y.max()) + 1, num_stalks=8,
                        num_layers=8, adj=True, odd=True, gate=True)
                    shared = common_state(template)
                    started = time.time()
                    common = {
                        "dataset": dataset, "split": split, "seed": seed,
                        "train_family": family, "lr": lr, "metric": metric,
                    }
                    try:
                        model = make_model(
                            upstream, "dnsd", family, data.x.size(1),
                            int(data.y.max()) + 1, 8, seed, shared).to(device)
                        val_samples = (args.stochastic_val_samples
                                       if family == "resampled_full" else 1)
                        val, test, epochs_run = train_one(
                            model, data, metric, lr, args.wd, args.epochs,
                            args.patience, seed, val_samples)
                        os.makedirs(checkpoint_root, exist_ok=True)
                        checkpoint = os.path.join(
                            checkpoint_root,
                            f"{dataset}_s{split}_seed{seed}_{family}.pt")
                        torch.save(model.state_dict(), checkpoint)
                        train_record = {
                            **common, "val_score": val, "test_score": test,
                            "epochs_run": epochs_run,
                            "train_seconds": time.time() - started,
                            "checkpoint": checkpoint, "status": "ok", "error": "",
                        }

                        _, native_score, _ = evaluate(
                            model, data, data.test_mask, metric, mode="native")
                        append_csv(eval_path, {
                            **common, "eval_assignment": "native",
                            "aggregation": "deterministic", "k": 1,
                            "score": native_score, "assignment_score_std": 0.0,
                        }, EVAL_FIELDS)
                        torch.manual_seed(seed + 1000003)
                        for aggregation, k, score, std in stochastic_evaluation(
                                model, data, metric, "resample",
                                args.eval_draws, args.eval_ks):
                            append_csv(eval_path, {
                                **common, "eval_assignment": "resampled",
                                "aggregation": aggregation, "k": k,
                                "score": score, "assignment_score_std": std,
                            }, EVAL_FIELDS)

                        if (dataset == args.mechanism_dataset
                                and family == "full"):
                            for row in map_diagnostics(
                                    model, data, args.sample_edges):
                                append_csv(
                                    map_path, {**common, **row}, MAP_FIELDS)
                            for row in roman_strata(
                                    model, data, metric, native_score):
                                append_csv(
                                    stratum_path, {**common, **row},
                                    STRATUM_FIELDS)
                        append_csv(train_path, train_record, TRAIN_FIELDS)
                        print(
                            f"{dataset} split={split} family={family} "
                            f"lr={lr:g} native={native_score:.4f} "
                            f"time={time.time()-started:.0f}s",
                            flush=True)
                    except Exception as exc:
                        append_csv(train_path, {
                            **common, "status": "failed",
                            "error": f"{type(exc).__name__}: {exc}",
                        }, TRAIN_FIELDS)
                        raise


if __name__ == "__main__":
    main()
