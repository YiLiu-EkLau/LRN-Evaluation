"""Audit an upstream DNSD/NSD or paper Full model state dictionary."""

import argparse
import json
import sys
from collections.abc import Mapping
from pathlib import Path

import torch

from lrn_evaluation.benchmarks import DATASETS, load_benchmark
from lrn_evaluation.dnsd import audit_dnsd_checkpoint


def load_weights(model, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, Mapping):
        for key in ("state_dict", "model_state_dict"):
            if isinstance(state.get(key), Mapping):
                state = state[key]
                break
    if not isinstance(state, Mapping) or not state or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
    ):
        raise ValueError("Pass a model state dictionary or a checkpoint with a state_dict field.")
    # Paper Full checkpoints store each native backbone tensor under "base.".
    if all(key.startswith("base.") for key in state):
        state = {key[5:]: value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--upstream-root", type=Path, required=True, help="Pinned DNSD checkout")
    parser.add_argument("--dataset", choices=DATASETS[:-1], required=True)
    parser.add_argument("--data-root", type=Path, default=Path("datasets/benchmarks"))
    parser.add_argument("--split", type=int, default=0)
    parser.add_argument("--seed", type=int, help="Edge shuffle seed (default: split index)")
    parser.add_argument("--architecture", choices=("dnsd", "nsd"), default="dnsd")
    parser.add_argument("--map-type", choices=("full", "diag", "ortho"), default="full")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-stalks", type=int, default=8)
    parser.add_argument("--backbone-options", type=json.loads, default={},
                        help="JSON overrides for the upstream constructor. DNSD defaults: "
                             "directional=true, odd=true, use_stalk_gate=true.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, help="Write the scores and drops to CSV")
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"Checkpoint file does not exist: {args.checkpoint}")
    if not (args.upstream_root / "models.py").is_file():
        parser.error("--upstream-root should contain the pinned DNSD models.py")
    if not isinstance(args.backbone_options, dict):
        parser.error("--backbone-options must be a JSON object")
    sys.path.insert(0, str(args.upstream_root.resolve()))
    from models import create_model

    graph = load_benchmark(args.dataset, root=args.data_root, split=args.split)
    options = dict(input_dim=graph.x.size(1), output_dim=int(graph.y.max()) + 1,
                   hidden_dim=args.hidden_dim, num_layers=args.layers, num_stalks=args.num_stalks)
    options.update(args.backbone_options)
    if args.architecture == "dnsd":
        if "adj" not in options:
            options.setdefault("directional", True)
        if "gate" not in options:
            options.setdefault("use_stalk_gate", True)
        options.setdefault("odd", True)
    model = create_model(f"{args.architecture}_{args.map_type}", **options)
    load_weights(model, args.checkpoint)
    scores = audit_dnsd_checkpoint(model.to(args.device), graph.to(args.device),
                                  metric=graph.lrn_metric,
                                  seed=args.split if args.seed is None else args.seed)
    print(scores.to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
