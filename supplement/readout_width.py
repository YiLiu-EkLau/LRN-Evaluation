"""Compute frozen one-map Jacobian nullity for tanh readout widths and post-map ReLU."""

import copy
import json
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from .frames import data_for
from experiments.run_label_only_frame import FrameClassifier, train_binary, accuracy

COMPONENTS = ["post_relu"] + [f"bottleneck_{k}" for k in range(1, 7)]


class Extended(FrameClassifier):
    def __init__(self, component):
        super().__init__(8, 6)
        self.component = component
        if component.startswith("bottleneck_"):
            width = int(component.split("_")[-1])
            self.projection = nn.Linear(6, width, bias=False)
            self.head = nn.Linear(width, 1)

    def downstream(self, z):
        if self.component == "post_relu":
            return self.head(F.relu(z)).squeeze(-1)
        return self.head(self.projection(z).tanh()).squeeze(-1)

    def forward(self, x):
        return self.downstream(self.representation(x))

    def with_first_map(self, x, first):
        table = torch.cat([first.unsqueeze(0), self.maps[1:]], dim=0)
        z = torch.einsum("gij,tgj->tgi", table, x).mean(1)
        return self.downstream(z)


def derivative(m, x):
    z = m.representation(x).detach().requires_grad_(True)
    logits = m.downstream(z)
    grad = torch.autograd.grad(logits.sum(), z)[0]
    jac = torch.einsum("ni,nj->nij", grad, x[:, 0]).reshape(len(x), 36) / 8
    return jac.detach(), grad.detach(), z.detach()


def rank_at(s, tol=1e-8):
    return int((s > s[0] * tol).sum()) if float(s[0]) > 0 else 0


def run(seed, eta, component, output):
    x, y, (tr, va, te) = data_for(seed, eta)
    torch.manual_seed(seed)
    m = Extended(component)
    epochs = train_binary(m, x, y, tr, va, 0.02, 1e-4, 1000, 150)
    checkpoint = output / "checkpoints" / f"eta{eta}_s{seed}_{component}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(m.state_dict(), checkpoint)
    m.eval()
    with torch.no_grad():
        logits = m(x)
        scores = {
            name: accuracy(logits, y, mask)
            for name, mask in [("train", tr), ("validation", va), ("test", te)]
        }
    m = copy.deepcopy(m).double()
    x = x.double()
    first = m.maps[0].detach().clone()
    jac, grad, z = derivative(m, x)
    jfit = jac[tr]
    s = torch.linalg.svdvals(jfit)
    rank = rank_at(s)
    validation_error = None
    if seed == 0 and eta == 0:
        direct = torch.autograd.functional.jacobian(
            lambda a: m.with_first_map(x[tr][:32], a), first, vectorize=True
        ).reshape(32, 36)
        validation_error = float((direct - jfit[:32]).abs().max())
        assert torch.allclose(direct, jfit[:32], atol=1e-11, rtol=1e-9)
    ranks = {
        str(n): {
            str(t): 36 - rank_at(torch.linalg.svdvals(jfit[:n]), t)
            for t in [1e-6, 1e-8, 1e-10]
        }
        for n in [64, 128, 256, 500]
    }
    ranks["all1000"] = {
        str(t): 36 - rank_at(torch.linalg.svdvals(jac), t) for t in [1e-6, 1e-8, 1e-10]
    }
    if component.startswith("bottleneck_"):
        width = m.projection.out_features
        assert rank <= 6 * width
    diagnostics = {}
    if component == "post_relu":
        diagnostics = dict(
            activation_patterns_train=len(torch.unique(z[tr].gt(0), dim=0)),
            activation_patterns_all=len(torch.unique(z.gt(0), dim=0)),
            positive_fractions=z[tr].gt(0).double().mean(0).tolist(),
        )
    return dict(
        status="ok",
        component=component,
        seed=seed,
        eta=eta,
        epochs_run=epochs,
        scores=scores,
        parameter_count=sum(p.numel() for p in m.parameters()),
        local_nullity=36 - rank,
        singular_values=s.tolist(),
        nullity_checks=ranks,
        downstream_gradient_rank=rank_at(torch.linalg.svdvals(grad[tr])),
        direct_jacobian_max_error=validation_error,
        activation_diagnostics=diagnostics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, default=10, choices=range(1, 11))
    parser.add_argument(
        "--components", nargs="+", choices=COMPONENTS, default=COMPONENTS
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    print("component,eta,seed,nullity_500,nullity_1000")
    for component in args.components:
        for eta in (0, 1):
            for seed in range(args.seeds):
                result = run(seed, eta, component, args.out)
                path = args.out / "runs" / f"eta{eta}_s{seed}_{component}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
                )
                tmp.replace(path)
                print(
                    component,
                    eta,
                    seed,
                    result["local_nullity"],
                    result["nullity_checks"]["all1000"]["1e-08"],
                    sep=",",
                    flush=True,
                )


if __name__ == "__main__":
    main()
