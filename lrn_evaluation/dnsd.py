"""Checkpoint evaluation for the upstream Deep Neural Sheaf Diffusion models."""

import torch
from torch import nn

from ._dnsd import AuditedSheaf
from .checkpoint import audit_checkpoint, node_score


def _backbone(model):
    base = model.base if isinstance(model, AuditedSheaf) else model
    if all(hasattr(base, name) for name in ("source_builders", "target_builders", "convs")):
        return base, "dnsd", ("source_builders.", "target_builders.")
    if all(hasattr(base, name) for name in ("builders", "convs")):
        return base, "nsd", ("builders.",)
    raise TypeError("Expected an upstream DNSD or NSD backbone. For another architecture, "
                    "pass its prediction callback to audit_checkpoint.")


def named_map_parameters(model: nn.Module):
    """Yield named restriction-map predictor parameters for map_snapshot."""
    base, _, prefixes = _backbone(model)
    return ((name, p) for name, p in base.named_parameters() if name.startswith(prefixes))


def audit_dnsd_checkpoint(model: nn.Module, data, *, mask=None, metric=None, seed=0):
    """Score the native, identity, edge-shuffled and layer-mean maps on one graph.

    Pass a trained upstream DNSD/NSD model or a native Full reference wrapper
    and PyG data on the same device. The default mask is data.test_mask.
    load_benchmark records the paper metric on its data object. For your own
    graph, supply metric="accuracy" or metric="roc_auc". The shuffle uses a
    single seeded permutation per layer for both ends of each edge.
    """
    base, architecture, _ = _backbone(model)
    if isinstance(model, AuditedSheaf) and (model.adapters is not None or
                                            model.train_map_mode != "native"):
        raise ValueError("This adapter expects a native map model. Audit custom "
                         "training controls by passing their predictor to audit_checkpoint.")
    mask = getattr(data, "test_mask", None) if mask is None else mask
    if mask is None:
        raise ValueError("Supply mask=... or set data.test_mask to the evaluation nodes.")
    metric = getattr(data, "lrn_metric", None) if metric is None else metric
    if metric not in ("accuracy", "roc_auc"):
        raise ValueError("Specify metric='accuracy' or metric='roc_auc' for this graph.")
    audited = AuditedSheaf(base, architecture, shuffle_seed=seed)

    def predict(wrapper, graph, mode):
        logits = wrapper(graph.x, graph.edge_index, map_mode=mode)
        if mode == "native":
            original = base(graph.x, graph.edge_index)
            if logits.shape != original.shape or not torch.allclose(
                logits, original, rtol=1e-4, atol=1e-5
            ):
                raise ValueError("The reference adapter changed this model's native logits. "
                                 "Pass an adapter for its forward path to audit_checkpoint.")
        return logits

    def score(logits, graph):
        return node_score(logits, graph.y, mask, metric)

    return audit_checkpoint(audited, data, predict=predict, score=score)
