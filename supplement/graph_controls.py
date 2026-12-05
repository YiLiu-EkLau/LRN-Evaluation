"""Fit fresh DNSD controls for test reassignment and training-budget checks."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F

from audit_utils.results import check_protocol
from experiments.run_upstream_dnsd_audit import (
    common_state,
    evaluate,
    load_data,
    make_model,
    metric_for,
)
from experiments.run_resampling_decomposition import map_diagnostics
from lrn_evaluation.checkpoint import node_score

DATASETS = ["roman-empire", "minesweeper", "amazon-ratings", "questions", "tolokers"]
FAMILIES = ["shuffled_full", "full", "resampled_full"]


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def make_jobs(grid, saved_rates=False):
    jobs = []
    for family in FAMILIES:
        for dataset in DATASETS:
            for split in range(10):
                candidates = [
                    r
                    for r in grid
                    if r.get("architecture", "dnsd") == "dnsd"
                    and r["dataset"] == dataset
                    and r["model"] == family
                    and int(r["split"]) == split
                    and r.get("status", "ok") == "ok"
                ]
                expected = 1 if saved_rates else 4
                if len(candidates) != expected:
                    raise ValueError(f"Expected {expected} rates for {dataset}/{family}/split {split}, found {len(candidates)}")
                if saved_rates:
                    best = candidates[0]
                    if int(best["seed"]) != split:
                        raise ValueError(f"Unexpected training seed for {dataset}/{family}/split {split}")
                else:
                    best = max(candidates, key=lambda r: float(r["val_score"]))
                jobs.append(
                    dict(
                        stage="selected",
                        dataset=dataset,
                        split=split,
                        seed=split,
                        family=family,
                        lr=float(best["lr"]),
                        epochs=500,
                        patience=100,
                    )
                )
                if not saved_rates:
                    jobs[-1].update(original_val=float(best["val_score"]), original_test=float(best["test_score"]))
    # Equal extensions for all three families. The four original short-budget
    # candidates remain available in the immutable original validation grid.
    for epochs, patience, rates in [
        (500, 100, [0.06, 0.1]),
        (1000, 300, [0.001, 0.003, 0.01, 0.03, 0.06, 0.1]),
    ]:
        for split in range(10):
            for lr in rates:
                for family in FAMILIES:
                    jobs.append(
                        dict(
                            stage="optimization",
                            dataset="roman-empire",
                            split=split,
                            seed=split,
                            family=family,
                            lr=lr,
                            epochs=epochs,
                            patience=patience,
                        )
                    )
    for job in jobs:
        job["job_id"] = (
            f"{job['stage']}_{job['dataset']}_s{job['split']}_"
            f"{job['family']}_lr{job['lr']:g}_e{job['epochs']}_p{job['patience']}"
        )
    return jobs


def train_traced(model, data, metric, job, trace_path, wd):
    torch.manual_seed(job["seed"])
    torch.cuda.manual_seed_all(job["seed"])
    optimizer = torch.optim.Adam(model.parameters(), lr=job["lr"], weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=20
    )
    best, state, stale, best_epoch = -float("inf"), None, 0, 0
    samples = 8 if job["family"] == "resampled_full" else 1
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "val_score", "lr", "stale_epochs"])
        for epoch in range(job["epochs"]):
            model.train()
            optimizer.zero_grad()
            logits = model(data.x, data.edge_index)
            loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            _, val, _ = evaluate(model, data, data.val_mask, metric, samples=samples)
            scheduler.step(val)
            if val > best:
                best = val
                best_epoch = epoch + 1
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                stale = 0
            else:
                stale += 1
            writer.writerow(
                [
                    epoch + 1,
                    float(loss.detach()),
                    val,
                    optimizer.param_groups[0]["lr"],
                    stale,
                ]
            )
            if epoch % 25 == 0:
                handle.flush()
            if stale >= job["patience"]:
                break
    model.load_state_dict(state)
    _, test, _ = evaluate(model, data, data.test_mask, metric, samples=samples)
    return dict(
        val_score=best,
        test_score=test,
        epochs_run=epoch + 1,
        best_epoch=best_epoch,
        stop_reason="early_stopping" if stale >= job["patience"] else "epoch_cap",
    )


@torch.no_grad()
def evaluate_assignments(model, data, metric, seed, draws):
    model.eval()
    training_logits, training_score, _ = evaluate(
        model,
        data,
        data.test_mask,
        metric,
        samples=8 if model.train_map_mode == "resample" else 1,
    )
    fixed_cache = (
        {k: v.clone() for k, v in model._permutation_cache.items()}
        if model.train_map_mode == "shuffle"
        else None
    )
    native_logits, native_score, _ = evaluate(
        model, data, data.test_mask, metric, mode="native"
    )
    # resample overrides the training mode; the fixed permutation cache and
    # shuffle_seed are preserved for the unchanged-training-assignment baseline.
    torch.manual_seed(seed + 1000003)
    logits = []
    scores = []
    for draw in range(draws):
        pred = model(data.x, data.edge_index, map_mode="resample")
        logits.append(pred)
        scores.append(
            node_score(pred, data.y, data.test_mask, metric)
        )
    stacked = torch.stack(logits)
    result = dict(
        training_assignment_score=training_score,
        native_assignment_score=native_score,
        fresh_draw_scores=scores,
        fresh_draw_mean=float(np.mean(scores)),
        fresh_draw_sd=float(np.std(scores, ddof=1)),
        training_minus_fresh_mean=training_score - float(np.mean(scores)),
    )
    result["logit_ensemble_scores"] = {
        str(k): node_score(
            stacked[:k].mean(0), data.y, data.test_mask, metric
        )
        for k in [1, 2, 4, 8, 16]
        if k <= draws
    }
    interventions = {}
    for mode in ["identity", "mean", "shuffle"]:
        pred, score, _ = evaluate(model, data, data.test_mask, metric, mode=mode)
        mask = data.test_mask
        interventions[mode] = dict(
            score=score,
            native_minus_score=native_score - score,
            flip_rate=float(
                native_logits[mask].argmax(-1).ne(pred[mask].argmax(-1)).float().mean()
            ),
            logit_l2=float((native_logits[mask] - pred[mask]).norm(dim=1).mean()),
        )
    result["interventions"] = interventions
    if model.train_map_mode == "shuffle":
        restored_logits, restored, _ = evaluate(model, data, data.test_mask, metric)
        cache_same = fixed_cache.keys() == model._permutation_cache.keys() and all(
            torch.equal(v, model._permutation_cache[k]) for k, v in fixed_cache.items()
        )
        assert cache_same, "fixed permutation cache changed during evaluation"
        # Repeated unchanged GPU inference itself can move AUROC by ~1e-6
        # through rounding/ties. Verify the assignment directly and logits at
        # numerical tolerance rather than requiring an invariant rank statistic.
        assert torch.allclose(
            restored_logits, training_logits, rtol=1e-5, atol=1e-5
        ), "restored logits differ beyond numerical tolerance"
        result["fixed_assignment_check"] = dict(
            cache_identical=cache_same,
            max_logit_difference=float((restored_logits - training_logits).abs().max()),
            score_difference=restored - training_score,
            atol=1e-5,
            rtol=1e-5,
        )
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream-root", required=True)
    p.add_argument("--out", required=True)
    sources = p.add_mutually_exclusive_group()
    sources.add_argument("--grid", help="Select learning rates from a completed four-rate validation grid")
    sources.add_argument("--rates", default="configs/selected_learning_rates.csv", help="CSV of selected learning rates from the paper")
    p.add_argument("--data-root", default="datasets/benchmarks")
    p.add_argument("--draws", type=int, default=16)
    p.add_argument("--job-limit", type=int)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument(
        "--stage", choices=["all", "selected", "optimization"], default="all"
    )
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    sys.path.insert(0, str(Path(args.upstream_root).resolve()))
    import models as upstream

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rate_source = Path(args.grid or args.rates)
    with rate_source.open(newline="", encoding="utf-8-sig") as f:
        grid = list(csv.DictReader(f))
    jobs = make_jobs(grid, saved_rates=args.grid is None)
    stages = ("selected", "optimization") if args.stage == "all" else (args.stage,)
    # The selected-rate audit and the expanded budget grid share an output directory.
    # Bind each stage to its own training jobs, independently of the input CSV format.
    for stage in stages:
        settings = {
            "stage": stage, "data_root": str(Path(args.data_root).resolve()),
            "upstream_models_sha256": hashlib.sha256((Path(args.upstream_root) / "models.py").read_bytes()).hexdigest(),
            "binary_score": "logit_margin",
            "training_jobs": [{k: v for k, v in job.items() if k not in {"original_val", "original_test"}}
                              for job in jobs if job["stage"] == stage],
        }
        if stage == "selected":
            settings["draws"] = args.draws
        existing = list((out / "runs").glob(f"{stage}_*.json"))
        existing.extend((out / "checkpoints").glob(f"{stage}_*.pt"))
        check_protocol(out / f"{stage}_settings.json", settings, existing)
    protocol_path = out / "protocol.json"
    previous = json.loads(protocol_path.read_text(encoding="utf-8")) if protocol_path.exists() else {}
    planned = [job for job in previous.get("jobs", []) if job["stage"] not in stages]
    planned.extend(job for job in jobs if job["stage"] in stages)
    sources_by_stage = previous.get("rate_sources", {})
    for stage in stages:
        sources_by_stage[stage] = {"file": rate_source.name, "sha256": hashlib.sha256(rate_source.read_bytes()).hexdigest()}
    atomic_json(
        protocol_path,
        dict(
            jobs=planned,
            draws=args.draws if "selected" in stages else previous.get("draws"),
            torch=torch.__version__,
            rate_sources=sources_by_stage,
            upstream_models_sha256=hashlib.sha256(
                (Path(args.upstream_root) / "models.py").read_bytes()
            ).hexdigest(),
            selection="validation only; original short-budget grid reused for unchanged candidates",
            confidence_unit="split; average permutation draws within each split first",
        ),
    )
    device = torch.device("cuda")
    assert torch.cuda.is_available()
    failures = 0
    failed_jobs = []
    finished = 0
    for job in jobs:
        if args.stage != "all" and job["stage"] != args.stage:
            continue
        result_path = out / "runs" / f"{job['job_id']}.json"
        if result_path.exists():
            previous = json.loads(result_path.read_text())
            saved_draws = previous.get("evaluation", {}).get("fresh_draw_scores", [])
            if previous.get("status") == "ok" and (
                job["stage"] != "selected" or (previous.get("evaluation_version") == 2 and len(saved_draws) == args.draws)
            ):
                if "original_test" in job and previous["job"] != job:
                    previous["job"] = job
                    previous["reproduction_test_difference"] = previous["training"]["test_score"] - job["original_test"]
                    atomic_json(result_path, previous)
                continue
        if args.job_limit is not None and finished >= args.job_limit:
            break
        started = time.time()
        atomic_json(
            out / "status.json",
            dict(state="running", job=job, started=started, pid=os.getpid()),
        )
        print("START", job["job_id"], flush=True)
        try:
            data = load_data(job["dataset"], args.data_root, job["split"]).to(device)
            metric = metric_for(data, "auto")
            torch.manual_seed(job["seed"])
            template = upstream.create_model(
                "dnsd_diag",
                input_dim=data.x.size(1),
                hidden_dim=64,
                output_dim=int(data.y.max()) + 1,
                num_stalks=8,
                num_layers=8,
                adj=True,
                odd=True,
                gate=True,
            )
            shared = common_state(template)
            model = make_model(
                upstream,
                "dnsd",
                job["family"],
                data.x.size(1),
                int(data.y.max()) + 1,
                8,
                job["seed"],
                shared,
            ).to(device)
            checkpoint = out / "checkpoints" / f"{job['job_id']}.pt"
            checkpoint.parent.mkdir(exist_ok=True)
            checkpoint_reused = checkpoint.exists()
            if checkpoint_reused:
                payload = torch.load(
                    checkpoint, map_location=device, weights_only=False
                )
                # Validation/test references depend on the selected rate source.
                for key, value in job.items():
                    if key not in ("original_val", "original_test"):
                        assert payload["job"][key] == value
                model.load_state_dict(payload["state_dict"])
                training = payload["training"]
            else:
                training = train_traced(
                    model,
                    data,
                    metric,
                    job,
                    out / "traces" / f"{job['job_id']}.csv",
                    5e-4,
                )
                torch.save(
                    dict(state_dict=model.state_dict(), job=job, training=training),
                    checkpoint,
                )
            result = dict(
                job=job,
                training=training,
                metric=metric,
                checkpoint=str(checkpoint),
                checkpoint_reused=checkpoint_reused,
                status="ok",
            )
            if job["stage"] == "selected":
                result["evaluation"] = evaluate_assignments(
                    model, data, metric, job["seed"], args.draws
                )
                result["evaluation_version"] = 2
                if job["family"] == "full":
                    result["maps"] = map_diagnostics(model, data, 20000)
                if "original_test" in job:
                    result["reproduction_test_difference"] = training["test_score"] - job["original_test"]
            result["seconds"] = time.time() - started
            atomic_json(result_path, result)
            failures = 0
            finished += 1
            print(
                "DONE",
                job["job_id"],
                f"val={training['val_score']:.5f} test={training['test_score']:.5f} seconds={result['seconds']:.1f}",
                flush=True,
            )
            del model, data, template
            torch.cuda.empty_cache()
        except Exception as e:
            atomic_json(
                result_path,
                dict(
                    job=job,
                    status="failed",
                    error=repr(e),
                    traceback=traceback.format_exc(),
                ),
            )
            traceback.print_exc()
            failed_jobs.append(job["job_id"])
            failures += 1
            if failures >= 3:
                raise RuntimeError(
                    "three consecutive job failures; inspect logs"
                ) from e
    atomic_json(
        out / "status.json",
        dict(
            state="failed" if failed_jobs else "finished_requested_queue",
            finished_this_process=finished,
            failed_jobs=failed_jobs,
            pid=os.getpid(),
            time=time.time(),
        ),
    )
    if failed_jobs:
        raise RuntimeError(f"{len(failed_jobs)} graph fits failed. See {out / 'status.json'}")


if __name__ == "__main__":
    main()
