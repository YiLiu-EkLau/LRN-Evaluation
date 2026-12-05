"""Initialization controls and local nonlinear scope diagnostics."""

import argparse
import copy
import json
import os
from pathlib import Path
import time
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F

from audit_utils.results import check_protocol
from experiments.run_label_only_frame import (
    FrameClassifier,
    accuracy,
    fit_identity_head,
    frames_with_alignment,
    masks,
    random_orthogonal,
    train_binary,
)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def data_for(seed, eta, n=1000, d=6, frames=8):
    g = torch.Generator().manual_seed(seed)
    labels = (torch.arange(n) % 2)[torch.randperm(n, generator=g)]
    signs = (2 * labels.float() - 1).view(n, 1, 1)
    latent = (2 * signs * torch.eye(d)[0].view(1, 1, d)).expand(n, frames, d).clone()
    latent += 0.75 * torch.randn(n, frames, d, generator=g)
    frame = frames_with_alignment(d, frames, eta, g)
    observed = torch.einsum("gij,tgj->tgi", frame, latent)
    return observed, labels, masks(n, g, torch.device("cpu"))


def energy(table, w):
    w = w / w.norm()
    visible = torch.einsum("i,gj->gij", w, torch.einsum("gij,i->gj", table, w))
    total = float(table.square().sum())
    null = float((table - visible).square().sum())
    return dict(
        total=total,
        null=null,
        visible=float(visible.square().sum()),
        null_fraction=null / total if total > 1e-20 else None,
    )


def initialization_run(seed, eta, init, epochs, patience):
    x, y, (tr, va, te) = data_for(seed, eta)
    torch.manual_seed(seed)
    model = FrameClassifier(8, 6)
    g = torch.Generator().manual_seed(seed + 700001)
    if init == "gaussian":
        a = torch.randn(8, 6, 6, generator=g)
        a = a / a.flatten(1).norm(dim=1)[:, None, None] * (6**0.5)
        with torch.no_grad():
            model.maps.copy_(a)
    elif init == "haar":
        with torch.no_grad():
            model.maps.copy_(torch.stack([random_orthogonal(6, g) for _ in range(8)]))
    initial = model.maps.detach().clone()
    w0 = model.head.weight.detach().flatten().clone()
    n_epochs = train_binary(model, x, y, tr, va, 0.02, 1e-4, epochs, patience)
    model.eval()
    with torch.no_grad():
        native = accuracy(model(x), y, te)
        identity = accuracy(model(x, "identity"), y, te)
    # Initializers use a separate Generator, preserving the same head RNG stream.
    head = fit_identity_head(x.mean(1), y, tr, va, 0.02, 1e-4, epochs, patience)
    with torch.no_grad():
        retrained = accuracy(head(x.mean(1)).squeeze(-1), y, te)
    final = model.maps.detach()
    wf = model.head.weight.detach().flatten()
    result = dict(
        seed=seed,
        eta=eta,
        initialization=init,
        epochs_run=n_epochs,
        native_score=native,
        post_identity_score=identity,
        retrained_identity_score=retrained,
        reliance_identity=native - identity,
        replacement_identity=native - retrained,
        initial_energy_initial_head=energy(initial, w0),
        initial_energy_final_head=energy(initial, wf),
        final_energy_final_head=energy(final, wf),
        update_energy_final_head=energy(final - initial, wf),
        update_norm=float((final - initial).norm()),
        initial_norm=float(initial.norm()),
        head_cosine=float(F.cosine_similarity(w0, wf, dim=0)),
    )
    if init in ["identity", "haar"]:
        assert (
            abs(result["initial_energy_initial_head"]["null_fraction"] - 5 / 6) < 2e-6
        )
    return result, dict(model=model.state_dict(), initial_maps=initial, initial_head=w0)


class ComponentClassifier(FrameClassifier):
    def __init__(self, component):
        super().__init__(8, 6)
        self.component = component
        if component in ["gate", "combined"]:
            self.gate = nn.Parameter(torch.zeros(6))
        if component in ["layernorm", "combined"]:
            self.norm = nn.LayerNorm(6)

    def transform(self, z):
        if self.component in ["tanh", "combined"]:
            z = torch.tanh(z)
        if self.component in ["gate", "combined"]:
            z = z * torch.sigmoid(self.gate)
        if self.component in ["layernorm", "combined"]:
            z = self.norm(z)
        return z

    def forward(self, x, mode="native", permutation=None):
        return self.head(
            self.transform(self.representation(x, mode, permutation))
        ).squeeze(-1)

    def with_first_map(self, x, first):
        table = torch.cat([first.unsqueeze(0), self.maps[1:]], dim=0)
        z = torch.einsum("gij,tgj->tgi", table, x).mean(1)
        return self.head(self.transform(z)).squeeze(-1)


def nonlinear_run(seed, eta, component, epochs, patience):
    x, y, (tr, va, te) = data_for(seed, eta)
    torch.manual_seed(seed)
    model = ComponentClassifier(component)
    n_epochs = train_binary(model, x, y, tr, va, 0.02, 1e-4, epochs, patience)
    model.eval()
    original_score = accuracy(model(x), y, te)
    # The Jacobian is for one map with every other parameter fixed. Multiple
    # inputs prevent the trivial single-output/single-input rank artifact.
    m = copy.deepcopy(model).double()
    x = x.double()
    first = m.maps[0].detach().clone()
    xfit = x[tr]
    xtest = x[te]
    ytest = y[te]
    jac = torch.autograd.functional.jacobian(
        lambda a: m.with_first_map(xfit, a), first, vectorize=True
    ).reshape(len(xfit), 36)
    _, sv, vh = torch.linalg.svd(jac, full_matrices=False)
    threshold = float(sv[0]) * 1e-8
    rank = int((sv > threshold).sum())
    null_basis = vh[rank:]
    ranks = {
        str(n): {
            str(tol): int(
                (
                    torch.linalg.svdvals(jac[:n])
                    > torch.linalg.svdvals(jac[:n])[0] * tol
                ).sum()
            )
            for tol in [1e-6, 1e-8]
        }
        for n in [64, 128, 256, len(xfit)]
    }
    if component in ["linear", "gate"]:
        assert rank == 6, (component, rank, sv.tolist())
    with torch.no_grad():
        baseline = m.with_first_map(xtest, first)
    # Removing tanh/LayerNorm leaves a linear reference classifier. A frozen
    # channel gate is itself linear and belongs in that effective classifier.
    w = m.head.weight.detach().flatten()
    if hasattr(m, "gate"):
        w = w * torch.sigmoid(m.gate.detach())
    w = w / w.norm()
    g = torch.Generator().manual_seed(seed + 800003)
    records = []
    for kind in ["linear_null", "empirical_local_null", "random"]:
        if kind == "empirical_local_null" and len(null_basis) == 0:
            continue
        for direction_id in range(5):
            if kind == "empirical_local_null":
                coeff = torch.randn(len(null_basis), generator=g, dtype=torch.float64)
                direction = (coeff @ null_basis).reshape(6, 6)
            else:
                direction = torch.randn(6, 6, generator=g, dtype=torch.float64)
                if kind == "linear_null":
                    direction = direction - w[:, None] * (w @ direction)[None, :]
            direction = direction / direction.norm() * first.norm()
            for scale in [0.001, 0.01, 0.1]:
                with torch.no_grad():
                    pred = m.with_first_map(xtest, first + scale * direction)
                diff = pred - baseline
                records.append(
                    dict(
                        kind=kind,
                        direction=direction_id,
                        relative_scale=scale,
                        logit_rms=float(diff.square().mean().sqrt()),
                        logit_max=float(diff.abs().max()),
                        flip_rate=float(pred.gt(0).ne(baseline.gt(0)).double().mean()),
                        accuracy=float(pred.gt(0).eq(ytest.bool()).double().mean()),
                    )
                )
    if component in ["linear", "gate"]:
        assert (
            max(r["logit_max"] for r in records if r["kind"] == "linear_null") < 1e-10
        )
    return (
        dict(
            seed=seed,
            eta=eta,
            component=component,
            epochs_run=n_epochs,
            native_score=original_score,
            map_index=0,
            jacobian_inputs=len(xfit),
            jacobian_rank=rank,
            local_nullity=36 - rank,
            singular_values=sv.tolist(),
            ranks_by_inputs_and_tolerance=ranks,
            perturbations=records,
            interpretation="finite-input local Jacobian and held-out finite perturbations",
        ),
        model.state_dict(),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", choices=["initialization", "nonlinear"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seeds", type=int)
    p.add_argument(
        "--etas",
        nargs="+",
        type=float,
        help="Use a subset of the published angular spreads.",
    )
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--patience", type=int, default=150)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.suite == "initialization":
        jobs = [
            dict(seed=s, eta=e, initialization=i)
            for e in [0, 0.25, 0.5, 0.75, 1]
            for s in range(args.seeds or 20)
            for i in ["identity", "gaussian", "haar"]
        ]
    else:
        jobs = [
            dict(seed=s, eta=e, component=c)
            for e in [0, 1]
            for s in range(args.seeds or 10)
            for c in ["linear", "tanh", "gate", "layernorm", "combined"]
        ]
    if args.etas is not None:
        supported = {j["eta"] for j in jobs}
        if not set(args.etas) <= supported:
            p.error(f"Supported angular spreads for {args.suite}: {sorted(supported)}")
        jobs = [j for j in jobs if j["eta"] in args.etas]
    check_protocol(
        out / "protocol.json",
        dict(
            suite=args.suite,
            epochs=args.epochs,
            patience=args.patience,
            device="cpu",
            dtype_training="float32",
            dtype_jacobian="float64",
            d=6,
            frames=8,
            n=1000,
        ),
        (out / "runs").glob("*.json"), jobs=jobs,
    )
    count = 0
    for job in jobs:
        name = f"eta{job['eta']:g}_s{job['seed']}_{job.get('initialization',job.get('component'))}"
        path = out / "runs" / f"{name}.json"
        if path.exists() and json.loads(path.read_text()).get("status") == "ok":
            continue
        if args.limit is not None and count >= args.limit:
            break
        started = time.time()
        save_json(
            out / "status.json",
            dict(state="running", job=job, pid=os.getpid(), time=started),
        )
        try:
            if args.suite == "initialization":
                result, checkpoint = initialization_run(
                    job["seed"],
                    job["eta"],
                    job["initialization"],
                    args.epochs,
                    args.patience,
                )
            else:
                result, checkpoint = nonlinear_run(
                    job["seed"],
                    job["eta"],
                    job["component"],
                    args.epochs,
                    args.patience,
                )
            result.update(status="ok", seconds=time.time() - started)
            (out / "checkpoints").mkdir(exist_ok=True)
            torch.save(checkpoint, out / "checkpoints" / f"{name}.pt")
            save_json(path, result)
            count += 1
            print(
                "DONE",
                args.suite,
                name,
                f"score={result['native_score']:.4f} seconds={result['seconds']:.2f}",
                flush=True,
            )
        except Exception as e:
            save_json(
                path,
                dict(
                    job=job,
                    status="failed",
                    error=repr(e),
                    traceback=traceback.format_exc(),
                ),
            )
            raise
    save_json(
        out / "status.json",
        dict(
            state="finished_requested_queue",
            finished_this_process=count,
            pid=os.getpid(),
            time=time.time(),
        ),
    )


if __name__ == "__main__":
    main()
