"""Label-only frame task for reliance, replacement, and map non-identifiability."""
from __future__ import annotations

import argparse
import csv
import math
import os
import time

from audit_utils.results import check_protocol

import torch
import torch.nn as nn
import torch.nn.functional as F


FIELDS = [
    "seed", "eta", "n", "d", "frames", "noise", "native_score",
    "post_identity_score", "post_shuffle_score", "post_mean_score",
    "retrained_identity_score", "reliance_identity", "replacement_identity",
    "effective_alignment", "null_energy_fraction", "map_movement",
    "epochs_run", "train_seconds", "status", "error",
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
        return {
            (int(row["seed"]), float(row["eta"]))
            for row in csv.DictReader(handle) if row["status"] == "ok"
        }


def random_orthogonal(d, generator):
    q, r = torch.linalg.qr(torch.randn(d, d, generator=generator))
    signs = torch.sign(torch.diagonal(r))
    signs[signs == 0] = 1
    return q @ torch.diag(signs)


def frames_with_alignment(d, count, eta, generator):
    frames = []
    for index in range(count):
        base = torch.eye(d)
        if d > 2:
            base[1:, 1:] = random_orthogonal(d - 1, generator)
        angle = eta * 2.0 * math.pi * index / count
        rotation = torch.eye(d)
        rotation[0, 0] = math.cos(angle)
        rotation[0, 1] = -math.sin(angle)
        rotation[1, 0] = math.sin(angle)
        rotation[1, 1] = math.cos(angle)
        frames.append(rotation @ base)
    return torch.stack(frames)


class FrameClassifier(nn.Module):
    def __init__(self, frames, d):
        super().__init__()
        self.maps = nn.Parameter(torch.eye(d).expand(frames, d, d).clone())
        self.head = nn.Linear(d, 1)

    def representation(self, observed, mode="native", permutation=None):
        if mode == "identity":
            maps = torch.eye(
                self.maps.size(-1), device=observed.device,
                dtype=observed.dtype).expand_as(self.maps)
        elif mode == "shuffle":
            maps = self.maps[permutation]
        elif mode == "mean":
            maps = self.maps.mean(0, keepdim=True).expand_as(self.maps)
        else:
            maps = self.maps
        return torch.einsum("gij,tgj->tgi", maps, observed).mean(1)

    def forward(self, observed, mode="native", permutation=None):
        return self.head(
            self.representation(observed, mode, permutation)).squeeze(-1)


def masks(n, generator, device):
    order = torch.randperm(n, generator=generator)
    train = torch.zeros(n, dtype=torch.bool)
    val = torch.zeros(n, dtype=torch.bool)
    test = torch.zeros(n, dtype=torch.bool)
    train[order[:n // 2]] = True
    val[order[n // 2:3 * n // 4]] = True
    test[order[3 * n // 4:]] = True
    return train.to(device), val.to(device), test.to(device)


@torch.no_grad()
def accuracy(logits, labels, mask):
    return float(logits[mask].gt(0).eq(labels[mask].bool()).float().mean())


def train_binary(model, observed, labels, train_mask, val_mask,
                 lr, wd, epochs, patience):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, state, stale, epochs_run = -1.0, None, 0, 0
    for epoch in range(epochs):
        epochs_run = epoch + 1
        model.train()
        optimizer.zero_grad()
        logits = model(observed)
        loss = F.binary_cross_entropy_with_logits(
            logits[train_mask], labels[train_mask].float())
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            val = accuracy(model(observed), labels, val_mask)
        if val > best:
            best = val
            state = {key: value.detach().clone()
                     for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(state)
    return epochs_run


def fit_identity_head(representation, labels, train_mask, val_mask,
                      lr, wd, epochs, patience):
    head = nn.Linear(representation.size(1), 1).to(representation.device)
    optimizer = torch.optim.Adam(head.parameters(), lr=lr, weight_decay=wd)
    best, state, stale = -1.0, None, 0
    for _ in range(epochs):
        head.train()
        optimizer.zero_grad()
        logits = head(representation).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(
            logits[train_mask], labels[train_mask].float())
        loss.backward()
        optimizer.step()
        head.eval()
        with torch.no_grad():
            val = accuracy(
                head(representation).squeeze(-1), labels, val_mask)
        if val > best:
            best = val
            state = {key: value.detach().clone()
                     for key, value in head.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    head.load_state_dict(state)
    return head


def run_one(args, seed, eta, device):
    started = time.time()
    generator = torch.Generator().manual_seed(seed)
    labels = (torch.arange(args.n) % 2)[
        torch.randperm(args.n, generator=generator)]
    signs = (2 * labels.float() - 1).view(args.n, 1, 1)
    latent = args.signal * signs * torch.eye(args.d)[0].view(1, 1, args.d)
    latent = latent.expand(args.n, args.frames, args.d).clone()
    latent += args.noise * torch.randn(
        args.n, args.frames, args.d, generator=generator)
    frame = frames_with_alignment(args.d, args.frames, eta, generator)
    observed = torch.einsum("gij,tgj->tgi", frame, latent).to(device)
    labels = labels.to(device)
    frame = frame.to(device)
    train_mask, val_mask, test_mask = masks(args.n, generator, device)

    torch.manual_seed(seed)
    model = FrameClassifier(args.frames, args.d).to(device)
    initial = model.maps.detach().clone()
    epochs_run = train_binary(
        model, observed, labels, train_mask, val_mask,
        args.lr, args.wd, args.epochs, args.patience)
    model.eval()
    permutation = torch.randperm(
        args.frames, generator=torch.Generator().manual_seed(seed + 991)
    ).to(device)
    with torch.no_grad():
        native_logits = model(observed)
        identity_logits = model(observed, "identity")
        shuffle_logits = model(observed, "shuffle", permutation)
        mean_logits = model(observed, "mean")
        native_score = accuracy(native_logits, labels, test_mask)
        post_identity = accuracy(identity_logits, labels, test_mask)
        post_shuffle = accuracy(shuffle_logits, labels, test_mask)
        post_mean = accuracy(mean_logits, labels, test_mask)
        identity_representation = observed.mean(1)

    identity_head = fit_identity_head(
        identity_representation, labels, train_mask, val_mask,
        args.lr, args.wd, args.epochs, args.patience)
    with torch.no_grad():
        identity_score = accuracy(
            identity_head(identity_representation).squeeze(-1),
            labels, test_mask)
        w = model.head.weight.squeeze(0)
        effective = torch.einsum("gji,j->gi", model.maps, w)
        target = torch.einsum(
            "gij,j->gi", frame, torch.eye(args.d, device=device)[0])
        alignment = F.cosine_similarity(effective, target, dim=1).mean()
        rank_one = torch.einsum(
            "i,gj->gij", w, effective) / w.square().sum().clamp_min(1e-12)
        residual = model.maps - rank_one
        null_fraction = (
            residual.square().sum() /
            model.maps.square().sum().clamp_min(1e-12))
        movement = (model.maps - initial).flatten(1).norm(dim=1).mean()
    return {
        "seed": seed, "eta": eta, "n": args.n, "d": args.d,
        "frames": args.frames, "noise": args.noise,
        "native_score": native_score,
        "post_identity_score": post_identity,
        "post_shuffle_score": post_shuffle,
        "post_mean_score": post_mean,
        "retrained_identity_score": identity_score,
        "reliance_identity": native_score - post_identity,
        "replacement_identity": native_score - identity_score,
        "effective_alignment": float(alignment),
        "null_energy_fraction": float(null_fraction),
        "map_movement": float(movement),
        "epochs_run": epochs_run,
        "train_seconds": time.time() - started,
        "status": "ok", "error": "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--etas", nargs="+", type=float,
                        default=(0, .25, .5, .75, 1))
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--d", type=int, default=6)
    parser.add_argument("--frames", type=int, default=8)
    parser.add_argument("--noise", type=float, default=.75)
    parser.add_argument("--signal", type=float, default=2.0)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--lr", type=float, default=.02)
    parser.add_argument("--wd", type=float, default=1e-4)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = os.path.join(args.out_dir, "raw.csv")
    settings = {k: v for k, v in vars(args).items()
                if k not in {"seeds", "etas", "out_dir", "resume"}}
    check_protocol(os.path.join(args.out_dir, "protocol.json"),
                   {"experiment": "label_only_frame", **settings}, [output])
    done = completed(output) if args.resume else set()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for eta in args.etas:
        for seed in range(args.seeds):
            if (seed, eta) in done:
                continue
            try:
                row = run_one(args, seed, eta, device)
                append_csv(output, row)
                print(
                    f"eta={eta:.2f} seed={seed:02d} "
                    f"native={row['native_score']:.3f} "
                    f"postI={row['post_identity_score']:.3f} "
                    f"retrainI={row['retrained_identity_score']:.3f} "
                    f"align={row['effective_alignment']:.3f}",
                    flush=True)
            except Exception as exc:
                append_csv(output, {
                    "seed": seed, "eta": eta, "n": args.n, "d": args.d,
                    "frames": args.frames, "noise": args.noise,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                raise


if __name__ == "__main__":
    main()
