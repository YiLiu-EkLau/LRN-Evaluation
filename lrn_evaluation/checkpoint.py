"""Checkpoint measurements for learned restriction maps in sheaf networks."""

import math
from collections.abc import Mapping
from typing import Callable, Iterable, Optional, Tuple

import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import Tensor, nn


def map_snapshot(named_parameters: Iterable[Tuple[str, Tensor]]) -> dict:
    """Copy the named map-predictor parameters to independent CPU tensors.

    Call this once at initialization and once after restoring the selected fit.
    Pass the same named parameters both times, e.g. model.maps.named_parameters().
    """
    snapshot = {}
    for name, parameter in named_parameters:
        if name in snapshot:
            raise ValueError(f"Duplicate map parameter name: {name}")
        if not isinstance(parameter, Tensor) or not parameter.is_floating_point():
            raise TypeError(f"Map parameter {name!r} must be a real floating-point tensor")
        snapshot[name] = parameter.detach().to(device="cpu", copy=True)
    if not snapshot:
        raise ValueError("Select at least one named map-predictor parameter")
    return snapshot


def map_movement(initial: Mapping, final: Mapping) -> float:
    """Compute RMS change over all selected scalar weights, matched by name."""
    if initial.keys() != final.keys():
        raise ValueError("Initial and final map snapshots must have the same parameter names")
    squared_sum = 0.0
    count = 0
    for name, before in initial.items():
        after = final[name]
        if before.shape != after.shape:
            raise ValueError(f"Map parameter {name!r} has different shapes in the two snapshots")
        delta = after.to(torch.float64) - before.to(torch.float64)
        squared_sum += delta.square().sum().item()
        count += delta.numel()
    if not count:
        raise ValueError("Map snapshots must contain at least one scalar weight")
    return math.sqrt(squared_sum / count)


def intervene_maps(
    source: Tensor, target: Tensor, mode: str, *, permutation: Optional[Tensor] = None
) -> Tuple[Tensor, Tensor]:
    """Transform the two maps of each edge, along the leading edge dimension.

    Maps may be dense [E, d_out, d_in], diagonal [E, d] or scalar [E].
    For identity, dense maps must be square. For shuffle, supply a permutation
    of 0..E-1. Use the same permutation for a given graph and layer across
    calls to measure a fixed assignment. Both endpoint maps move together.
    """
    if source.ndim not in (1, 2, 3) or target.ndim != source.ndim:
        raise ValueError("Use scalar [E], diagonal [E,d] or dense [E,d_out,d_in] map pairs")
    n_edges = source.shape[0]
    if target.shape[0] != n_edges or source.device != target.device:
        raise ValueError("Source and target maps must share the edge count and device")
    if permutation is not None and mode != "shuffle":
        raise ValueError("Supply an edge permutation only for the shuffle intervention")
    if mode == "native":
        return source, target
    if mode == "shuffle":
        if not isinstance(permutation, Tensor) or permutation.dtype != torch.long:
            raise ValueError("Shuffle requires a torch.long permutation of the edges")
        order = permutation.to(source.device)
        if order.shape != (n_edges,) or not torch.equal(
            torch.sort(order).values, torch.arange(n_edges, device=order.device)
        ):
            raise ValueError(f"Shuffle requires each edge index 0..{n_edges - 1} exactly once")
        return source[order], target[order]
    if mode == "identity":
        if source.ndim < 3:
            return torch.ones_like(source), torch.ones_like(target)
        if source.shape[1] != source.shape[2] or target.shape[1] != target.shape[2]:
            raise ValueError("Dense identity replacement requires square restriction maps")
        source_eye = torch.eye(source.size(1), dtype=source.dtype, device=source.device)
        target_eye = torch.eye(target.size(1), dtype=target.dtype, device=target.device)
        return source_eye.expand_as(source), target_eye.expand_as(target)
    if mode == "mean":
        if not n_edges:
            return source, target
        return (source.mean(0, keepdim=True).expand_as(source),
                target.mean(0, keepdim=True).expand_as(target))
    raise ValueError(f"Unknown map intervention: {mode!r}")


def node_score(logits: Tensor, labels: Tensor, mask: Tensor, metric: str) -> float:
    """Score one node-classification split using raw logits.

    For binary tasks, pass one logit per node, or two logits with class 1
    as the positive class. Labels are [N] or [N,1]. The mask is a boolean
    vector of length N or a vector of held-out node indices.
    """
    if labels.ndim == 2 and labels.shape[1] == 1:
        labels = labels[:, 0]
    if labels.ndim != 1 or logits.ndim not in (1, 2) or logits.size(0) != labels.numel():
        raise ValueError("Expected one label per node and logits of shape [N], [N,1] or [N,C]")
    if not logits.is_floating_point() or (logits.ndim == 2 and logits.size(1) == 0):
        raise ValueError("Expected real floating-point logits with at least one output per node")
    if mask.ndim != 1 or mask.dtype not in (torch.bool, torch.int32, torch.int64):
        raise ValueError("Pass a one-dimensional boolean mask or integer node indices")
    if mask.dtype == torch.bool:
        if mask.numel() != labels.numel():
            raise ValueError("The boolean mask must have one entry per node")
    elif ((mask < 0) | (mask >= labels.numel())).any():
        raise ValueError("Node index is outside the logits array")
    idx = mask.to(logits.device)
    y = labels.to(logits.device)[idx]
    z = logits[idx]
    if not y.numel() or not torch.isfinite(z).all() or not torch.isfinite(y).all():
        raise ValueError("Select at least one node with finite logits and labels")
    one_logit = z.ndim == 1 or z.size(1) == 1
    n_classes = 2 if one_logit else z.size(1)
    if ((y < 0) | (y >= n_classes) | (y != y.long())).any():
        raise ValueError("Labels must be integer class indices within the model's output range")
    if metric == "accuracy":
        predicted = z.reshape(-1).gt(0).long() if one_logit else z.argmax(dim=1)
        return predicted.eq(y).float().mean().item()
    if metric == "roc_auc":
        if n_classes != 2 or y.unique().numel() != 2:
            raise ValueError("Binary roc_auc requires both classes 0 and 1 on the selected nodes")
        # Binary log-odds preserve ranks even when softmax rounds to 0 or 1.
        z = z.detach().cpu().double()
        positive = z.reshape(-1) if one_logit else z[:, 1] - z[:, 0]
        return float(roc_auc_score(y.detach().cpu().long().numpy(), positive.numpy()))
    raise ValueError(f"Unknown node metric: {metric!r}; use 'accuracy' or 'roc_auc'")


def audit_checkpoint(
    model: nn.Module,
    data,
    *,
    predict: Callable,
    score: Callable,
    modes: Iterable[str] = ("identity", "shuffle", "mean"),
) -> pd.DataFrame:
    """Evaluate native and intervened predictions from one fitted model.

    predict(model, data, mode) applies the requested mode during a forward
    pass. score(predictions, data) returns a finite higher-is-better score on
    the same examples for every mode. Each row reports mode, score and the
    native-minus-mode drop. Custom intervention names are passed to predict.
    Use deterministic evaluation or matched draws inside predict when the
    model uses stochastic inference. Original module training flags are
    restored after evaluation, including when a callback raises an error.
    """
    if isinstance(modes, str):
        raise TypeError("Pass a sequence of intervention names, e.g. ['shuffle']")
    interventions = list(modes)
    if any(not isinstance(mode, str) or not mode for mode in interventions):
        raise ValueError("Each intervention name must be a non-empty string")
    if len(set(interventions)) != len(interventions):
        raise ValueError("Intervention names must be unique")
    ordered_modes = ["native"] + [mode for mode in interventions if mode != "native"]
    training_flags = [(module, module.training) for module in model.modules()]
    scores = []
    try:
        model.eval()
        with torch.no_grad():
            for mode in ordered_modes:
                value = float(score(predict(model, data, mode), data))
                if not math.isfinite(value):
                    raise ValueError(f"Scorer returned a non-finite value for {mode!r}")
                scores.append(value)
    finally:
        for module, training in training_flags:
            module.training = training
    return pd.DataFrame({"mode": ordered_modes, "score": scores,
                         "drop": [scores[0] - value for value in scores]})
