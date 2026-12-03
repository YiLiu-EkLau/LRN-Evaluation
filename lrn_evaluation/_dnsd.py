"""Layerwise map interventions for the reference NSD and DNSD backbones."""
import torch
from torch import nn


class BudgetAdapter(nn.Module):
    """A node-wise MLP sized to a requested restriction-builder budget."""
    def __init__(self, width, target):
        super().__init__()
        hidden = max(1, int((target - width) // (2 * width + 1)))
        self.net = nn.Sequential(
            nn.Linear(width, hidden), nn.SiLU(), nn.Linear(hidden, width))

    def forward(self, x):
        return x + self.net(x)


def fixed_permutation(edge_count, device, seed, layer):
    generator = torch.Generator().manual_seed(seed + 1009 * (layer + 1))
    return torch.randperm(edge_count, generator=generator).to(device)


class AuditedSheaf(nn.Module):
    def __init__(self, base, architecture, train_map_mode="native",
                 adapter_budget=0, shuffle_seed=0):
        super().__init__()
        self.base = base
        self.architecture = architecture
        self.train_map_mode = train_map_mode
        self.shuffle_seed = shuffle_seed
        self.adapters = nn.ModuleList([
            BudgetAdapter(base.hidden_dim, adapter_budget)
            for _ in range(base.num_layers)
        ]) if adapter_budget else None
        self.last_maps = []
        self._permutation_cache = {}
        self.intervention_edge_mask = None

    def _transform(self, source, target, mode, layer):
        if mode == "identity":
            eye = torch.eye(self.base.num_stalks, device=source.device,
                            dtype=source.dtype)
            source = eye.expand_as(source)
            target = eye.expand_as(target)
        elif mode == "shuffle":
            cache_key = (layer, source.size(0), source.device.type, source.device.index)
            permutation = self._permutation_cache.get(cache_key)
            if permutation is None:
                permutation = fixed_permutation(
                    source.size(0), source.device, self.shuffle_seed, layer)
                self._permutation_cache[cache_key] = permutation
            source, target = source[permutation], target[permutation]
        elif mode == "resample":
            permutation = torch.randperm(source.size(0), device=source.device)
            source, target = source[permutation], target[permutation]
        elif mode == "mean":
            source = source.mean(0, keepdim=True).expand_as(source)
            target = target.mean(0, keepdim=True).expand_as(target)
        elif mode == "mean_mask":
            if self.intervention_edge_mask is None:
                raise RuntimeError("mean_mask requires intervention_edge_mask")
            mask = self.intervention_edge_mask.to(source.device)
            source_mean = source.mean(0, keepdim=True)
            target_mean = target.mean(0, keepdim=True)
            source = source.clone()
            target = target.clone()
            source[mask] = source_mean
            target[mask] = target_mean
        elif mode != "native":
            raise ValueError(mode)
        return source, target

    def forward(self, x, edge_index, map_mode=None):
        mode = map_mode or self.train_map_mode
        x = self.base.lin_in(x)
        self.last_maps = []
        for layer in range(self.base.num_layers):
            if self.architecture == "nsd":
                source = self.base.builders[layer](x, edge_index)
                target = source
            else:
                source = self.base.source_builders[layer](x, edge_index)
                target = self.base.target_builders[layer](x, edge_index)
            source, target = self._transform(source, target, mode, layer)
            self.last_maps.append((source, target))
            x = self.base.convs[layer](x, edge_index, source, target)
            if getattr(self.base, "norms", None) is not None:
                if self.base.layer_norm_mode == "embedding":
                    x = self.base.norms[layer](x)
                elif self.base.layer_norm_mode == "stalk":
                    n = x.size(0)
                    x = self.base.norms[layer](x.view(
                        n, self.base.num_stalks, self.base.stalk_dim)).view(n, -1)
            if self.adapters is not None:
                x = self.adapters[layer](x)
        return self.base.lin_out(x)
