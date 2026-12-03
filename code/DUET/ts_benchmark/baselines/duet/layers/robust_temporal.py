"""Causal observations, masked RevIN and DUET's temporal mixture of experts."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .linear_extractor_cluster import Linear_extractor_cluster, SparseDispatcher


@dataclass
class History:
    valid: torch.Tensor
    completeness: torch.Tensor
    tail_completeness: torch.Tensor
    level_diff: torch.Tensor
    anomaly: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    standardized: torch.Tensor
    spectral_input: torch.Tensor


def screen_spikes(x, mask, width=16, threshold=3.0):
    """Compare each observed point with the preceding observed points."""
    previous = F.pad(x.masked_fill(~mask, torch.nan), (0, 0, width, 0), value=torch.nan)
    previous = previous.unfold(1, width, 1)[:, :-1].contiguous()
    center = previous.nanmedian(dim=-1, keepdim=True).values
    mad = (previous - center).abs().nanmedian(dim=-1).values
    tested = previous.isfinite().sum(dim=-1) >= 4
    deviation = (x - center.squeeze(-1)).abs()
    spikes = mask & tested & (deviation > threshold * (1.4826 * mad).clamp_min(.05))
    return mask & ~spikes, spikes


def forward_fill(values, valid):
    """Carry the latest valid value forward, starting at zero."""
    times = torch.arange(values.shape[1], device=values.device)[None, :, None]
    last = torch.where(valid, times, 0).cummax(dim=1).values
    return values.masked_fill(~valid, 0.0).gather(1, last)


def prepare_history(x, mask, screen=True):
    """Use one set of valid-point statistics at each forecast origin."""
    if screen:
        valid, spikes = screen_spikes(x, mask)
    else:
        valid, spikes = mask, torch.zeros_like(mask)

    raw = x.masked_fill(~valid, 0.0)
    count = valid.sum(dim=1, keepdim=True)
    center = raw.sum(dim=1, keepdim=True) / count.clamp_min(1)
    squared = (raw - center).square().masked_fill(~valid, 0.0)
    variance = squared.sum(dim=1, keepdim=True) / count.clamp_min(1)
    scale = torch.where(count > 0, (variance + 1e-5).sqrt(), 1.0)
    standardized = forward_fill((raw - center) / scale, valid)
    spectral_input = forward_fill(raw, valid)

    tail = valid[:, -24:]
    half = x.shape[1] // 2
    early_count = valid[:, :half].sum(dim=1)
    tail_count = tail.sum(dim=1)
    mean_early = raw[:, :half].sum(dim=1) / early_count.clamp_min(1)
    mean_tail = raw[:, -24:].sum(dim=1) / tail_count.clamp_min(1)
    level_diff = (mean_tail - mean_early) / scale.squeeze(1)
    level_diff = level_diff.masked_fill((tail_count == 0) | (early_count == 0), 0.0)
    completeness = valid.float().mean(dim=1)
    tail_completeness = tail.float().mean(dim=1)
    anomaly = spikes.sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return History(valid, completeness, tail_completeness, level_diff, anomaly, center,
                   scale, standardized, spectral_input)


class MaskRevIN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.affine_weight = nn.Parameter(torch.ones(channels))
        self.affine_bias = nn.Parameter(torch.zeros(channels))

    def forward(self, history):
        return history.standardized * self.affine_weight + self.affine_bias

    def denormalize(self, prediction, history, delta_center=0.0):
        weight = self.affine_weight
        safe_weight = torch.where(weight.abs() >= 1e-5, weight,
                                  torch.where(weight >= 0, 1e-5, -1e-5))
        center = history.center + delta_center
        return (prediction - self.affine_bias) / safe_weight * history.scale + center


def channel_batch(x):
    return x.transpose(1, 2).reshape(-1, x.shape[1], 1)


class RobustTemporalCluster(Linear_extractor_cluster):
    """Use DUET's gates, expert projections and load balancing on masked histories."""

    def __init__(self, config):
        super().__init__(config)
        self.revin = MaskRevIN(config.enc_in)

    def route(self, history):
        return self.gate(channel_batch(self.revin(history)))

    def forward(self, history):
        normalized = channel_batch(self.revin(history))
        gates, load = self.noisy_top_k_gating(normalized, self.training)
        balance = self.cv_squared(gates.sum(0)) + self.cv_squared(load)
        dispatcher = SparseDispatcher(self.num_experts, gates)
        expert_outputs = [
            expert(inputs)
            for expert, inputs in zip(self.experts, dispatcher.dispatch(normalized), strict=True)
        ]
        mixed = dispatcher.combine(expert_outputs)
        return mixed.view(*history.completeness.shape, -1), balance
