"""Controlled boundary between learned transport and task-used transport.

Frame maps are learned from an explicit correspondence objective in every
condition.  The knob eta changes only whether frame variation touches the
label-bearing coordinate, separating map recovery from downstream necessity.
"""
from __future__ import annotations

import argparse
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from audit_utils.results import append_csv, check_protocol, read_csv


FIELDS = [
    "seed", "eta", "n", "d", "frames", "noise", "map_steps", "head_steps",
    "analytic_identity_signal", "map_oracle_error", "map_displacement", "map_train_movement",
    "native_score", "post_identity_score", "post_shuffle_score", "post_mean_score",
    "retrained_identity_score", "capacity_score", "reliance_identity",
    "reliance_shuffle", "necessity_identity", "necessity_capacity",
    "train_seconds", "status", "error",
]


def random_orthogonal(d, generator):
    q, r = torch.linalg.qr(torch.randn(d, d, generator=generator))
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1
    return q @ torch.diag(signs)


def frames_with_alignment(d, count, eta, generator):
    frames = []
    for k in range(count):
        base = torch.eye(d)
        if d > 2:
            base[1:, 1:] = random_orthogonal(d - 1, generator)
        angle = eta * 2.0 * math.pi * k / count
        signal_rotation = torch.eye(d)
        signal_rotation[0, 0] = math.cos(angle)
        signal_rotation[0, 1] = -math.sin(angle)
        signal_rotation[1, 0] = math.sin(angle)
        signal_rotation[1, 1] = math.cos(angle)
        frames.append(signal_rotation @ base)
    return torch.stack(frames)


class MapTable(nn.Module):
    def __init__(self, count, d):
        super().__init__()
        eye = torch.eye(d).expand(count, d, d).clone()
        self.maps = nn.Parameter(eye)

    def forward(self):
        return self.maps


class Head(nn.Module):
    def __init__(self, d, hidden=0):
        super().__init__()
        self.net = (nn.Linear(d, 2) if hidden == 0 else nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 2)))

    def forward(self, x):
        return self.net(x)


def fit_head(x, y, train_mask, val_mask, steps, seed, hidden=0):
    torch.manual_seed(seed)
    model = Head(x.size(1), hidden=hidden).to(x.device)
    opt = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=1e-4)
    best, state = -1.0, None
    for step in range(steps):
        model.train(); opt.zero_grad()
        loss = F.cross_entropy(model(x[train_mask]), y[train_mask])
        loss.backward(); opt.step()
        if step % 5 == 0 or step == steps - 1:
            model.eval()
            with torch.no_grad():
                score = (model(x[val_mask]).argmax(-1) == y[val_mask]).float().mean().item()
            if score >= best:
                best = score
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    return model


@torch.no_grad()
def score(model, x, y, mask):
    return (model(x[mask]).argmax(-1) == y[mask]).float().mean().item()


def make_masks(n, generator, device):
    perm = torch.randperm(n, generator=generator)
    train = torch.zeros(n, dtype=torch.bool)
    val = torch.zeros(n, dtype=torch.bool)
    test = torch.zeros(n, dtype=torch.bool)
    train[perm[:n // 2]] = True
    val[perm[n // 2:3 * n // 4]] = True
    test[perm[3 * n // 4:]] = True
    return train.to(device), val.to(device), test.to(device)


def run_one(args, seed, eta, device):
    started = time.time()
    cpu_gen = torch.Generator().manual_seed(seed)
    y = (torch.arange(args.n) % 2)[torch.randperm(args.n, generator=cpu_gen)]
    signs = (2 * y.float() - 1).view(args.n, 1, 1)
    latent = args.signal * signs * torch.eye(args.d)[0].view(1, 1, args.d)
    latent = latent.expand(args.n, args.frames, args.d).clone()
    latent += args.noise * torch.randn(args.n, args.frames, args.d, generator=cpu_gen)
    frame = frames_with_alignment(args.d, args.frames, eta, cpu_gen)
    observed = torch.einsum("gij,tgj->tgi", frame, latent)
    target_maps = frame.transpose(1, 2)

    y = y.to(device); observed = observed.to(device); target_maps = target_maps.to(device)
    train_mask, val_mask, test_mask = make_masks(args.n, cpu_gen, device)

    torch.manual_seed(seed)
    learner = MapTable(args.frames, args.d).to(device)
    initial = learner.maps.detach().clone()
    opt = torch.optim.Adam(learner.parameters(), lr=0.05)
    for _ in range(args.map_steps):
        opt.zero_grad()
        loss = F.mse_loss(learner(), target_maps)
        loss.backward(); opt.step()
    learned = learner().detach()

    native_x = torch.einsum("gij,tgj->tgi", learned, observed).mean(1)
    identity_x = observed.mean(1)
    perm = torch.randperm(args.frames, generator=torch.Generator().manual_seed(seed + 991)).to(device)
    shuffled_x = torch.einsum("gij,tgj->tgi", learned[perm], observed).mean(1)
    mean_map = learned.mean(0)
    mean_x = torch.einsum("ij,tgj->tgi", mean_map, observed).mean(1)

    native_head = fit_head(native_x, y, train_mask, val_mask, args.head_steps, seed)
    native_score = score(native_head, native_x, y, test_mask)
    post_identity = score(native_head, identity_x, y, test_mask)
    post_shuffle = score(native_head, shuffled_x, y, test_mask)
    post_mean = score(native_head, mean_x, y, test_mask)

    identity_head = fit_head(identity_x, y, train_mask, val_mask, args.head_steps, seed)
    identity_score = score(identity_head, identity_x, y, test_mask)
    # The nonlinear control has more trainable capacity than the linear native head.
    capacity_head = fit_head(identity_x, y, train_mask, val_mask,
                             args.head_steps, seed, hidden=args.capacity_hidden)
    capacity_score = score(capacity_head, identity_x, y, test_mask)

    eye = torch.eye(args.d, device=device)
    roots = [complex(math.cos(eta * 2 * math.pi * g / args.frames),
                     math.sin(eta * 2 * math.pi * g / args.frames))
             for g in range(args.frames)]
    analytic_signal = abs(sum(roots) / args.frames)
    return {
        "seed": seed, "eta": eta, "n": args.n, "d": args.d,
        "frames": args.frames, "noise": args.noise, "map_steps": args.map_steps,
        "head_steps": args.head_steps, "analytic_identity_signal": analytic_signal,
        "map_oracle_error": float((learned - target_maps).flatten(1).norm(dim=1).mean()),
        "map_displacement": float((learned - eye).flatten(1).norm(dim=1).mean()),
        "map_train_movement": float((learned - initial).flatten(1).norm(dim=1).mean()),
        "native_score": native_score, "post_identity_score": post_identity,
        "post_shuffle_score": post_shuffle, "post_mean_score": post_mean,
        "retrained_identity_score": identity_score, "capacity_score": capacity_score,
        "reliance_identity": native_score - post_identity,
        "reliance_shuffle": native_score - post_shuffle,
        "necessity_identity": native_score - identity_score,
        "necessity_capacity": native_score - capacity_score,
        "train_seconds": time.time() - started, "status": "ok", "error": "",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--etas", nargs="+", type=float, default=[0, .25, .5, .75, 1])
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--d", type=int, default=6)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--noise", type=float, default=.75)
    ap.add_argument("--signal", type=float, default=2.0)
    ap.add_argument("--map-steps", type=int, default=200)
    ap.add_argument("--head-steps", type=int, default=300)
    ap.add_argument("--capacity-hidden", type=int, default=64)
    ap.add_argument("--out", default="results/task_alignment_boundary/raw.csv")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    settings = {k: v for k, v in vars(args).items()
                if k not in {"seeds", "etas", "out", "resume"}}
    check_protocol(args.out + ".protocol.json",
                   {"experiment": "task_alignment_boundary", **settings}, [args.out])
    done = set()
    if args.resume:
        done = {(int(r["seed"]), float(r["eta"])) for r in read_csv(args.out)
                if r.get("status") == "ok"}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    for eta in args.etas:
        for seed in range(args.seeds):
            if (seed, eta) in done:
                continue
            try:
                row = run_one(args, seed, eta, device)
                append_csv(args.out, row, FIELDS)
                print(f"eta={eta:.2f} seed={seed:02d} native={row['native_score']:.3f} "
                      f"postI={row['post_identity_score']:.3f} "
                      f"retrainI={row['retrained_identity_score']:.3f} "
                      f"maperr={row['map_oracle_error']:.4f} "
                      f"time={row['train_seconds']:.1f}s", flush=True)
            except Exception as exc:
                row = {"seed": seed, "eta": eta, "n": args.n, "d": args.d,
                       "frames": args.frames, "noise": args.noise,
                       "map_steps": args.map_steps, "head_steps": args.head_steps,
                       "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                append_csv(args.out, row, FIELDS)
                print(f"eta={eta:.2f} seed={seed:02d} FAILED: {row['error']}", flush=True)
                raise


if __name__ == "__main__":
    main()
