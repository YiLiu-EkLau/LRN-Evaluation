"""Compare single- and multi-draw assignment gradients under two training protocols."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import t

ROOT = None
DATA_ROOT = None
BRANCH = "neighbor"
upstream = None
from audit_utils.results import check_protocol
from experiments.run_upstream_dnsd_audit import (
    AuditedSheaf,
    common_state,
    load_data,
    make_model,
)

RATES = [0.001, 0.003, 0.01, 0.03]
FIXED_FAMILIES = ["Full", "R1", "R4", "R8"]
BRIDGE_FAMILIES = ["Full", "R1", "R8"]
DEVICE = torch.device("cuda:0")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(state):
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        h.update(key.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def seed(*parts):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little"
    ) % (2**63 - 1)


def cpu_state(model):
    return {
        key: value.detach().cpu().clone() for key, value in model.state_dict().items()
    }


def controlled_transform(self, source, target, mode, layer):
    if mode == "resample":
        permutation = torch.randperm(
            source.size(0), device=source.device, generator=self.assignment_rng
        )
        if getattr(self, "capture_assignments", False):
            self.captured_assignments.append(permutation.detach().clone())
        return source[permutation], target[permutation]
    return AuditedSheaf._transform(self, source, target, mode, layer)


def attach_rng(model):
    model.assignment_rng = torch.Generator(device=DEVICE).manual_seed(0)
    model._transform = types.MethodType(controlled_transform, model)
    return model


def initialize(split, data):
    path = ROOT / "initializations" / f"split_{split}.pt"
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        assert payload["sha256"] == digest(payload["state_dict"])
        return payload
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(split)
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
        model = make_model(
            upstream,
            "dnsd",
            "full",
            data.x.size(1),
            int(data.y.max()) + 1,
            8,
            split,
            common_state(template),
        )
        state = cpu_state(model)
    payload = dict(
        state_dict=state,
        sha256=digest(state),
        split=split,
        parameters=sum(p.numel() for p in model.parameters()),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    del template, model
    return payload


def build(split, data, family, state=None):
    with torch.random.fork_rng(devices=[0]):
        model = make_model(
            upstream,
            "dnsd",
            "full",
            data.x.size(1),
            int(data.y.max()) + 1,
            8,
            split,
            {},
        ).to(DEVICE)
    if state is None:
        state = initialize(split, data)["state_dict"]
    if BRANCH == "coboundary":
        model.base.directional = False
        for conv in model.base.convs:
            conv.directional = False
    model.load_state_dict(state, strict=True)
    model.train_map_mode = "native" if family == "Full" else "resample"
    attach_rng(model)
    assert not any(
        isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules()
    )
    return model


def gradient_vector(model):
    return torch.cat(
        [
            (
                p.grad.detach().flatten()
                if p.grad is not None
                else torch.zeros_like(p).flatten()
            )
            for p in model.parameters()
        ]
    )


def accumulate(model, data, k, xi_seed, assignment_seeds, joint=False):
    """One shared non-assignment random state, independent complete forwards."""
    losses = []
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(xi_seed)
        ordinary_cpu = torch.get_rng_state()
        ordinary_cuda = torch.cuda.get_rng_state(0)
        for draw in range(k):
            torch.set_rng_state(ordinary_cpu)
            torch.cuda.set_rng_state(ordinary_cuda, 0)
            model.assignment_rng.manual_seed(assignment_seeds[draw])
            logits = model(data.x, data.edge_index)
            loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite data loss")
            losses.append(loss if joint else loss.detach())
            if not joint:
                (loss / k).backward()
            model.last_maps = []
        if joint:
            (sum(losses) / k).backward()
    return float(torch.stack([x.detach() for x in losses]).mean())


@torch.no_grad()
def assess(model, data, mask, split, bank, draws, ensemble_primary=False):
    modes = [(m, m.training) for m in model.modules()]
    buffers = {name: value.detach().clone() for name, value in model.named_buffers()}
    assignment_state = model.assignment_rng.get_state().clone()
    model.eval()
    values = []
    losses = []
    sum8 = None
    count = 1 if model.train_map_mode == "native" else draws
    try:
        with torch.random.fork_rng(devices=[0]):
            for draw in range(count):
                torch.manual_seed(seed("evaluation_xi", split, bank, draw))
                model.assignment_rng.manual_seed(
                    seed("evaluation_assignment", split, bank, draw)
                )
                logits = model(data.x, data.edge_index)
                selected = logits[mask]
                labels = data.y[mask]
                values.append(float(selected.argmax(-1).eq(labels).float().mean()))
                losses.append(float(F.cross_entropy(selected, labels)))
                if draw < 8:
                    sum8 = selected.clone() if sum8 is None else sum8 + selected
                model.last_maps = []
        ensemble = float(sum8.argmax(-1).eq(data.y[mask]).float().mean())
        return dict(
            score=ensemble if ensemble_primary else float(np.mean(values)),
            mean_score=float(np.mean(values)),
            draw_scores=values,
            draw_sd=float(np.std(values, ddof=1)) if count > 1 else 0.0,
            ensemble8=ensemble,
            mean_loss=float(np.mean(losses)),
            draws=count,
            bank=bank,
        )
    finally:
        for name, value in model.named_buffers():
            value.copy_(buffers[name])
        for module, mode in modes:
            module.training = mode
        model.assignment_rng.set_state(assignment_state)
        model.last_maps = []


def job_id(job):
    return f"{job['protocol']}_s{job['split']}_{job['family']}_lr{job['lr']:g}"


def checkpoint_path(job, label):
    return ROOT / "results/checkpoints" / f"{job_id(job)}_{label}.pt"


def save_checkpoint(model, job, step, label, val, init_hash, optimizer=None):
    path = checkpoint_path(job, label)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        state_dict=cpu_state(model),
        job=job,
        step=step,
        val=val,
        initialization_hash=init_hash,
    )
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    torch.save(payload, path)
    return str(path)


def train_job(job, pilot=False):
    started = time.time()
    split = job["split"]
    jid = job_id(job)
    data = load_data("roman-empire", str(DATA_ROOT), split).to(DEVICE)
    initial = initialize(split, data)
    model = build(split, data, job["family"], initial["state_dict"])
    assert digest(model.state_dict()) == initial["sha256"]
    assert sum(p.numel() for p in model.parameters()) == initial["parameters"]
    k = 1 if job["family"] == "Full" else int(job["family"][1:])
    fixed = job["protocol"] == "fixed"
    optimizer = torch.optim.Adam(model.parameters(), lr=job["lr"], weight_decay=5e-4)
    scheduler = (
        None
        if fixed
        else torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=20
        )
    )
    cap = job.get("updates", 500)
    best = -math.inf
    best_step = 0
    stale = 0
    clipped = 0
    torch.cuda.reset_peak_memory_stats()
    trace = ROOT / ("pilot" if pilot else "results/traces") / f"{jid}.csv"
    trace.parent.mkdir(parents=True, exist_ok=True)
    train_seconds = 0.0
    eval_seconds = 0.0
    print("TRAIN_START", jid, "K", k, flush=True)
    with trace.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "step",
                "loss",
                "lr",
                "preclip_norm",
                "clipped",
                "update_norm",
                "validation_score",
                "validation_mean_score",
                "train_seconds",
            ],
        )
        writer.writeheader()
        for step in range(1, cap + 1):
            begin = time.time()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            seeds = [seed("train_assignment", split, step, draw) for draw in range(k)]
            loss = accumulate(model, data, k, seed("train_xi", split, step), seeds)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(norm):
                raise FloatingPointError("nonfinite gradient")
            before = (
                torch.nn.utils.parameters_to_vector(model.parameters()).detach().clone()
            )
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            update_norm = float(
                (
                    torch.nn.utils.parameters_to_vector(model.parameters()).detach()
                    - before
                ).norm()
            )
            was_clipped = float(norm) > 1.0
            clipped += int(was_clipped)
            elapsed = time.time() - begin
            train_seconds += elapsed
            val = None
            if not fixed or step % 10 == 0 or step == cap:
                begin = time.time()
                val = assess(
                    model,
                    data,
                    data.val_mask,
                    split,
                    "validation",
                    8,
                    ensemble_primary=not fixed,
                )
                eval_seconds += time.time() - begin
                if scheduler is not None:
                    scheduler.step(val["score"])
                if val["score"] > best:
                    best = val["score"]
                    best_step = step
                    stale = 0
                    if not pilot:
                        save_checkpoint(
                            model, job, step, "best", val, initial["sha256"]
                        )
                else:
                    stale += 1
            if not pilot and step in [100, 500]:
                save_checkpoint(model, job, step, f"step{step}", val, initial["sha256"])
            writer.writerow(
                dict(
                    step=step,
                    loss=loss,
                    lr=lr,
                    preclip_norm=float(norm),
                    clipped=int(was_clipped),
                    update_norm=update_norm,
                    validation_score=val["score"] if val else "",
                    validation_mean_score=val["mean_score"] if val else "",
                    train_seconds=elapsed,
                )
            )
            if step % 10 == 0:
                file.flush()
                write_json(
                    ROOT / "progress.json",
                    dict(
                        stage="pilot" if pilot else "training",
                        job=jid,
                        step=step,
                        cap=cap,
                        validation=val["score"] if val else None,
                        time=time.time(),
                        pid=os.getpid(),
                    ),
                )
                print(
                    "STEP", jid, step, "val", val["score"] if val else None, flush=True
                )
            if not fixed and stale >= 100:
                break
    final_val = val
    record = dict(
        status="ok",
        job=job,
        job_id=jid,
        parameters=initial["parameters"],
        initialization_hash=initial["sha256"],
        updates=step,
        forward_backward_count=step * k,
        best_validation=best,
        best_step=best_step,
        final_validation=final_val,
        clip_fraction=clipped / step,
        train_seconds=train_seconds,
        validation_seconds=eval_seconds,
        seconds=time.time() - started,
        peak_memory_bytes=torch.cuda.max_memory_allocated(),
        final_lr=optimizer.param_groups[0]["lr"],
        trace=str(trace),
        test_accessed=False,
    )
    if not pilot:
        record["final_checkpoint"] = save_checkpoint(
            model, job, step, "final", final_val, initial["sha256"]
        )
        record["best_checkpoint"] = str(checkpoint_path(job, "best"))
        write_json(ROOT / "results/runs" / f"{jid}.json", record)
    del before, model, data, optimizer, scheduler, initial
    gc.collect()
    torch.cuda.empty_cache()
    print("TRAIN_DONE", jid, "seconds", round(record["seconds"], 2), flush=True)
    return record


def preflight():
    from torch_geometric.data import Data

    torch.manual_seed(71)
    x = torch.randn(48, 9, device=DEVICE)
    edge = torch.randint(48, (2, 144), device=DEVICE)
    data = Data(
        x=x,
        edge_index=edge,
        y=torch.arange(48, device=DEVICE) % 3,
        train_mask=torch.arange(48, device=DEVICE) < 32,
        val_mask=torch.arange(48, device=DEVICE) >= 32,
    )

    def small():
        base = upstream.create_model(
            "dnsd_full",
            input_dim=9,
            hidden_dim=16,
            output_dim=3,
            num_stalks=4,
            num_layers=2,
            adj=True,
            odd=True,
            gate=True,
        )
        if BRANCH == "coboundary":
            base.directional = False
            for conv in base.convs:
                conv.directional = False
        return attach_rng(AuditedSheaf(base, "dnsd", "resample").to(DEVICE))

    a = small()
    b = small()
    b.load_state_dict(a.state_dict())
    a.train()
    b.train()
    assert all(float(getattr(m, "stalk_dropout", 0.0)) == 0 for m in a.modules())
    # Original single-draw implementation and the independent-generator path.
    a._transform = types.MethodType(AuditedSheaf._transform, a)
    s = seed("preflight", 1)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(s)
        loss = F.cross_entropy(
            a(data.x, data.edge_index)[data.train_mask], data.y[data.train_mask]
        )
        loss.backward()
    loss_b = accumulate(b, data, 1, seed("xi", 1), [s])
    g1 = gradient_vector(a)
    g2 = gradient_vector(b)
    assert torch.allclose(g1, g2, atol=3e-6, rtol=3e-4), (g1 - g2).abs().max().item()
    original_loss_diff = abs(float(loss) - loss_b)
    assert original_loss_diff < 1e-5
    opta = torch.optim.Adam(a.parameters(), lr=0.01, weight_decay=5e-4)
    optb = torch.optim.Adam(b.parameters(), lr=0.01, weight_decay=5e-4)
    torch.nn.utils.clip_grad_norm_(a.parameters(), 1.0)
    torch.nn.utils.clip_grad_norm_(b.parameters(), 1.0)
    opta.step()
    optb.step()
    update_difference = float(
        (
            torch.nn.utils.parameters_to_vector(a.parameters())
            - torch.nn.utils.parameters_to_vector(b.parameters())
        )
        .abs()
        .max()
    )
    assert update_difference < 3e-5, update_difference
    attach_rng(a)
    b.load_state_dict(a.state_dict())
    a.zero_grad()
    b.zero_grad()
    draws = [seed("preflight", 2, k) for k in range(4)]
    la = accumulate(a, data, 4, 123, draws, joint=False)
    ga = gradient_vector(a).clone()
    lb = accumulate(b, data, 4, 123, draws, joint=True)
    gb = gradient_vector(b).clone()
    assert abs(la - lb) < 1e-5 and torch.allclose(ga, gb, atol=3e-6, rtol=3e-4)
    # Pair-preserving bijection and independent permutations.
    source = torch.arange(40, device=DEVICE).float().view(10, 2, 2)
    target = source + 1000
    a.capture_assignments = True
    a.captured_assignments = []
    for draw in range(4):
        a.assignment_rng.manual_seed(draws[draw])
        src, tgt = a._transform(source, target, "resample", 0)
        perm = a.captured_assignments[-1]
        assert torch.equal(torch.sort(perm).values, torch.arange(10, device=DEVICE))
        assert torch.equal(src, source[perm]) and torch.equal(tgt, target[perm])
    assert len({tuple(p.cpu().tolist()) for p in a.captured_assignments}) == 4
    a.capture_assignments = False
    a.captured_assignments = []
    # Complete downstream map recomputation on every forward.
    calls = [0]

    def hook(module, inputs, outputs):
        calls[0] += 1

    hooks = [
        m.register_forward_hook(hook)
        for m in list(a.base.source_builders) + list(a.base.target_builders)
    ]
    a.zero_grad()
    accumulate(a, data, 4, 123, draws)
    assert calls[0] == 4 * 2 * a.base.num_layers
    for h in hooks:
        h.remove()
    # Check stochastic masks with nonzero dropout, including non-assignment variation.
    for m in a.modules():
        if hasattr(m, "stalk_dropout"):
            m.stalk_dropout = 0.25
    a.zero_grad()
    l1 = accumulate(a, data, 1, 111, [draws[0]])
    gg1 = gradient_vector(a).clone()
    a.zero_grad()
    l2 = accumulate(a, data, 1, 111, [draws[0]])
    gg2 = gradient_vector(a).clone()
    assert abs(l1 - l2) < 1e-5 and torch.allclose(gg1, gg2, atol=3e-6, rtol=3e-4)
    a.zero_grad()
    l3 = accumulate(a, data, 1, 112, [draws[0]])
    assert abs(l1 - l3) > 1e-7
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state(0).clone()
    arng = a.assignment_rng.get_state().clone()
    states = digest(a.state_dict())
    was = a.training
    assess(a, data, data.val_mask, 0, "preflight_validation", 4)
    assert torch.equal(cpu_rng, torch.get_rng_state()) and torch.equal(
        cuda_rng, torch.cuda.get_rng_state(0)
    )
    assert (
        torch.equal(arng, a.assignment_rng.get_state())
        and states == digest(a.state_dict())
        and a.training == was
    )
    result = dict(
        status="passed",
        original_k1_loss_error=original_loss_diff,
        original_k1_gradient_max_error=float((g1 - g2).abs().max()),
        adam_update_max_error=update_difference,
        accumulation_gradient_max_error=float((ga - gb).abs().max()),
        map_pairs_preserved=True,
        independent_permutations=True,
        full_forward_builder_calls=calls[0],
        paired_dropout_verified=True,
        evaluation_restores_rng_and_state=True,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(0),
    )
    write_json(ROOT / "preflight.json", result)
    print("PREFLIGHT_PASSED", json.dumps(result), flush=True)
    del a, b, opta, optb, data, loss, g1, g2, ga, gb, gg1, gg2
    gc.collect()
    torch.cuda.empty_cache()
    return result


def probe(job):
    split = job["split"]
    label = job["label"]
    started = time.time()
    data = load_data("roman-empire", str(DATA_ROOT), split).to(DEVICE)
    if label == "init":
        payload = initialize(split, data)
        state = payload["state_dict"]
        source = str(ROOT / "initializations" / f"split_{split}.pt")
    else:
        source = str(
            checkpoint_path(
                dict(protocol="fixed", split=split, family=job["family"], lr=0.01),
                f"step{job['step']}",
            )
        )
        payload = torch.load(source, map_location="cpu", weights_only=False)
        state = payload["state_dict"]
    model = build(split, data, "R1", state)
    before = digest(model.state_dict())
    model.train()
    dimension = sum(p.numel() for p in model.parameters())
    stats = {
        k: dict(
            n=0,
            sum_vector=torch.zeros(dimension, dtype=torch.float64),
            sum_norm2=0.0,
            norm2=[],
        )
        for k in [1, 4, 8]
    }
    sums = {k: torch.zeros(dimension, dtype=torch.float64) for k in [4, 8]}
    for draw in range(128):
        model.zero_grad(set_to_none=True)
        accumulate(
            model,
            data,
            1,
            seed("probe_xi", split),
            [seed("probe_assignment", split, draw)],
        )
        g = gradient_vector(model).double().cpu()
        for k in [1, 4, 8]:
            if k > 1:
                sums[k] += g
                if (draw + 1) % k:
                    continue
                value = sums[k] / k
                sums[k].zero_()
            else:
                value = g
            q = float(value.dot(value))
            stats[k]["sum_vector"] += value
            stats[k]["sum_norm2"] += q
            stats[k]["norm2"].append(q)
            stats[k]["n"] += 1
        if (draw + 1) % 16 == 0:
            write_json(
                ROOT / "progress.json",
                dict(
                    stage="gradient_probe",
                    job=job,
                    draw=draw + 1,
                    time=time.time(),
                    pid=os.getpid(),
                ),
            )
    summary = {}
    for k, z in stats.items():
        n = z["n"]
        mean = z["sum_vector"] / n
        var = (z["sum_norm2"] - n * float(mean.dot(mean))) / (n - 1)
        summary[str(k)] = dict(
            groups=n,
            variance=var,
            sum_norm2=z["sum_norm2"],
            mean_gradient_norm=float(mean.norm()),
            group_norm2=z["norm2"],
        )
    assert summary["1"]["variance"] > 0
    assert digest(model.state_dict()) == before
    result = dict(
        status="ok",
        job=job,
        source=source,
        source_sha256=sha(source),
        state_sha256=before,
        gradients=128,
        statistics=summary,
        ratio4=summary["4"]["variance"] / summary["1"]["variance"],
        ratio8=summary["8"]["variance"] / summary["1"]["variance"],
        seconds=time.time() - started,
    )
    write_json(ROOT / "results/probes" / f"s{split}_{label}.json", result)
    print("PROBE_DONE", label, split, result["ratio4"], result["ratio8"], flush=True)
    del model, data, payload, state
    gc.collect()
    torch.cuda.empty_cache()
    return result


def ci(values, alpha=0.05):
    a = np.asarray(values, dtype=float)
    n = len(a)
    sd = float(a.std(ddof=1))
    h = float(t.ppf(1 - alpha / 2, n - 1) * sd / math.sqrt(n))
    return dict(
        n=n,
        mean=float(a.mean()),
        sd=sd,
        ci_low=float(a.mean() - h),
        ci_high=float(a.mean() + h),
    )


def exact_p(values):
    a = np.asarray(values)
    observed = abs(float(a.mean()))
    samples = (
        np.asarray(list(itertools.product([-1.0, 1.0], repeat=len(a)))) @ a / len(a)
    )
    return float(np.mean(np.abs(samples) >= observed - 1e-12))


def evaluate_suite(protocol, anchor=False):
    families = FIXED_FAMILIES if protocol == "fixed" else BRIDGE_FAMILIES
    rates = [0.01] if anchor else RATES
    name = protocol + ("_anchor" if anchor else "_grid")
    records = {}
    for split in range(10):
        for family in families:
            for lr in rates:
                job = dict(protocol=protocol, split=split, family=family, lr=lr)
                record = json.loads(
                    (ROOT / "results/runs" / f"{job_id(job)}.json").read_text()
                )
                assert record["status"] == "ok"
                records[(split, family, lr)] = record
    endpoints = ["final", "best"] if protocol == "fixed" else ["best"]
    selections = []
    for endpoint in endpoints:
        for split in range(10):
            for family in families:

                def val(lr):
                    record = records[(split, family, lr)]
                    return (
                        record["final_validation"]["score"]
                        if endpoint == "final"
                        else record["best_validation"]
                    )

                lr = max(rates, key=val)
                selections.append(
                    dict(
                        endpoint=endpoint,
                        split=split,
                        family=family,
                        lr=lr,
                        val=val(lr),
                    )
                )
    # Selections are written before any test scoring in this task.
    write_json(ROOT / "results/selections" / f"{name}.json", selections)
    evaluated = {}
    outputs = []
    for split in range(10):
        data = load_data("roman-empire", str(DATA_ROOT), split).to(DEVICE)
        for family in families:
            for lr in rates:
                record = records[(split, family, lr)]
                for endpoint in endpoints:
                    key = (split, family, lr, endpoint)
                    out = (
                        ROOT
                        / "results/evaluations"
                        / f'{record["job_id"]}_{endpoint}.json'
                    )
                    if out.exists():
                        result = json.loads(out.read_text())
                    else:
                        source = record[endpoint + "_checkpoint"]
                        payload = torch.load(
                            source, map_location="cpu", weights_only=False
                        )
                        model = build(split, data, family, payload["state_dict"])
                        score = assess(
                            model,
                            data,
                            data.test_mask,
                            split,
                            "test",
                            32,
                            ensemble_primary=protocol == "bridge",
                        )
                        result = dict(
                            status="ok",
                            protocol=protocol,
                            split=split,
                            family=family,
                            lr=lr,
                            endpoint=endpoint,
                            step=payload["step"],
                            source=source,
                            source_sha256=sha(source),
                            evaluation=score,
                        )
                        write_json(out, result)
                        del model, payload
                        gc.collect()
                        torch.cuda.empty_cache()
                    evaluated[key] = result
                    outputs.append(
                        dict(
                            protocol=protocol,
                            split=split,
                            family=family,
                            lr=lr,
                            endpoint=endpoint,
                            step=result["step"],
                            score=result["evaluation"]["score"],
                            mean_score=result["evaluation"]["mean_score"],
                            ensemble8=result["evaluation"]["ensemble8"],
                        )
                    )
        del data
        gc.collect()
        torch.cuda.empty_cache()
    summaries = []
    for endpoint in endpoints:
        for strategy in ["selected"] + [f"lr{lr:g}" for lr in rates]:
            scores = {family: [] for family in families}
            chosen = {family: [] for family in families}
            for split in range(10):
                for family in families:
                    lr = (
                        next(
                            z["lr"]
                            for z in selections
                            if z["endpoint"] == endpoint
                            and z["split"] == split
                            and z["family"] == family
                        )
                        if strategy == "selected"
                        else float(strategy[2:])
                    )
                    scores[family].append(
                        evaluated[(split, family, lr, endpoint)]["evaluation"]["score"]
                    )
                    chosen[family].append(lr)
            contrasts = {}
            for family in families[1:]:
                g = np.array(scores["Full"]) - np.array(scores[family])

                contrasts["G" + family[1:]] = dict(
                    **ci(g), values=g.tolist(), exact_p=exact_p(g)
                )
                if family != "R1" and "R1" in scores:
                    d = np.array(scores[family]) - np.array(scores["R1"])
                    contrasts["D" + family[1:]] = dict(
                        **ci(d), values=d.tolist(), exact_p=exact_p(d)
                    )
            for key in ["G8", "D8"] if "D8" in contrasts else []:
                contrasts[key]["joint_two_contrasts_ci"] = ci(
                    contrasts[key]["values"], alpha=0.025
                )
            dkeys = [key for key in ["D4", "D8"] if key in contrasts]
            ordered = sorted(dkeys, key=lambda key: contrasts[key]["exact_p"])
            previous = 0.0
            for rank, key in enumerate(ordered):
                previous = max(
                    previous,
                    min(1.0, (len(ordered) - rank) * contrasts[key]["exact_p"]),
                )
                contrasts[key]["holm_p_improvement_family"] = previous
            summaries.append(
                dict(
                    protocol=protocol,
                    endpoint=endpoint,
                    strategy=strategy,
                    absolute={key: ci(value) for key, value in scores.items()},
                    selected_rates=chosen,
                    contrasts=contrasts,
                )
            )
    write_json(
        ROOT / "results/summaries" / f"{name}.json",
        dict(
            complete=True,
            rows=outputs,
            summaries=summaries,
            metric="accuracy",
            primary_endpoint="final" if protocol == "fixed" else "best",
            scoring=(
                "mean of individual accuracies"
                if protocol == "fixed"
                else "eight-logit average"
            ),
            confidence_unit="10 paired official splits",
            time=time.time(),
        ),
    )
    csvpath = ROOT / "results/summaries" / f"{name}_scores.csv"
    with csvpath.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(outputs[0]))
        writer.writeheader()
        writer.writerows(outputs)
    print("EVALUATION_COMPLETE", name, flush=True)
    return dict(status="ok", name=name, rows=len(outputs))


def main():
    global ROOT, DATA_ROOT, BRANCH, upstream, FIXED_FAMILIES, BRIDGE_FAMILIES
    p = argparse.ArgumentParser(
        description="Assignment-gradient noise controls on Roman-Empire."
    )
    p.add_argument(
        "--upstream-root",
        type=Path,
        required=True,
        help="Directory containing upstream DNSD models.py",
    )
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--branch", choices=("neighbor", "coboundary"), default="neighbor")
    p.add_argument("--mode", choices=("preflight", "run"), default="run")
    args = p.parse_args()
    BRANCH = args.branch
    ROOT = args.out.resolve() / BRANCH
    DATA_ROOT = args.data_root.resolve()
    sys.path.insert(0, str(args.upstream_root.resolve()))
    import models as upstream_models

    upstream = upstream_models
    if not torch.cuda.is_available():
        p.error("These experiments require CUDA. Run the synthetic controls on CPU.")
    outputs = list((ROOT / "initializations").glob("*.pt"))
    outputs.extend((ROOT / "results/runs").glob("*.json"))
    check_protocol(ROOT / "run_settings.json", {
        "experiment": "assignment_noise", "branch": BRANCH, "data_root": str(DATA_ROOT),
        "upstream_models_sha256": sha(args.upstream_root / "models.py"),
    }, outputs)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    preflight()
    if args.mode == "preflight":
        return
    if BRANCH == "coboundary":
        FIXED_FAMILIES = BRIDGE_FAMILIES = ["Full", "R8"]
    for protocol, families in (("fixed", FIXED_FAMILIES), ("bridge", BRIDGE_FAMILIES)):
        for split in range(10):
            for lr in RATES:
                for family in families:
                    job = dict(protocol=protocol, split=split, lr=lr, family=family)
                    path = ROOT / "results/runs" / f"{job_id(job)}.json"
                    if not path.exists():
                        train_job(job)
        evaluate_suite(protocol)
    if BRANCH == "neighbor":
        for split in range(3):
            probe(dict(split=split, label="init"))
            for family in ("R1", "R8"):
                for step in (100, 500):
                    probe(
                        dict(
                            split=split,
                            label=f"{family}_step{step}",
                            family=family,
                            step=step,
                        )
                    )
        ratios = [
            json.loads(p.read_text())["ratio8"]
            for p in (ROOT / "results/probes").glob("*.json")
        ]
        assert len(ratios) == 15
        write_json(
            ROOT / "results/summaries/gradient_variance.json",
            dict(median_ratio8=float(np.median(ratios))),
        )


if __name__ == "__main__":
    main()
