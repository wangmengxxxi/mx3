"""Causal observations, masked RevIN and DUET's temporal mixture of experts."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .linear_extractor_cluster import Linear_extractor_cluster, SparseDispatcher


@dataclass
class History:
    observed: torch.Tensor
    valid: torch.Tensor
    completeness: torch.Tensor
    anomaly: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    standardized: torch.Tensor
    spectral_input: torch.Tensor


def screen_spikes(x, mask, width=16, threshold=5.0):
    """Compare each observed point with the preceding observed points."""
    previous = F.pad(x.masked_fill(~mask, torch.nan), (0, 0, width, 0), value=torch.nan)
    previous = previous.unfold(1, width, 1)[:, :-1].contiguous()
    center = previous.nanmedian(dim=-1, keepdim=True).values
    mad = (previous - center).abs().nanmedian(dim=-1).values
    tested = previous.isfinite().sum(dim=-1) >= 4
    deviation = (x - center.squeeze(-1)).abs()
    spikes = mask & tested & (deviation > threshold * (1.4826 * mad).clamp_min(.05))
    return mask & ~spikes, spikes


def prepare_history(x, mask, screen=True):
    """Gather parameter-free statistics once for each observed history."""
    if screen:
        valid, spikes = screen_spikes(x, mask)
    else:
        valid, spikes = mask, torch.zeros_like(mask)

    raw = x.masked_fill(~valid, 0.0)
    count = valid.cumsum(dim=1, dtype=x.dtype)
    center = raw.cumsum(1) / count.clamp_min(1.0)
    variance = raw.square().cumsum(1) / count.clamp_min(1.0) - center.square()
    scale = torch.where(count > 0, (variance.clamp_min(0.0) + 1e-5).sqrt(), 1.0)
    standardized = ((raw - center) / scale).masked_fill(~valid, 0.0)
    # Forward-fill the screened history for the original FFT mask.
    times = torch.arange(x.shape[1], device=x.device)[None, :, None]
    last = torch.where(valid, times, 0).cummax(dim=1).values
    spectral_input = raw.gather(1, last)
    completeness = valid.float().mean(dim=1)
    anomaly = spikes.sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return History(raw, valid, completeness, anomaly, center[:, -1:], scale[:, -1:],
                   standardized, spectral_input)


def causal_decomposition(x, valid, kernel):
    """Masked trailing mean and residual, both in [batch, time, channel] order."""
    sums = x.cumsum(1)
    counts = valid.cumsum(1, dtype=x.dtype)
    if kernel < x.shape[1]:
        sums = sums - F.pad(sums[:, :-kernel], (0, 0, kernel, 0))
        counts = counts - F.pad(counts[:, :-kernel], (0, 0, kernel, 0))
    trend = sums / counts.clamp_min(1.0)
    return (x - trend).masked_fill(~valid, 0.0), trend


class MaskRevIN(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.affine_weight = nn.Parameter(torch.ones(channels))
        self.affine_bias = nn.Parameter(torch.zeros(channels))

    def forward(self, history):
        affine = history.standardized * self.affine_weight + self.affine_bias
        return affine.masked_fill(~history.valid, 0.0)

    def denormalize(self, prediction, history):
        weight = self.affine_weight
        safe_weight = torch.where(weight.abs() >= 1e-5, weight,
                                  torch.where(weight >= 0, 1e-5, -1e-5))
        return (prediction - self.affine_bias) / safe_weight * history.scale + history.center


def channel_batch(x):
    return x.transpose(1, 2).reshape(-1, x.shape[1], 1)


class RobustTemporalCluster(Linear_extractor_cluster):
    """Use DUET's gates, expert projections and load balancing on masked histories."""

    def __init__(self, config):
        super().__init__(config)
        self.revin = MaskRevIN(config.enc_in)
        self.kernel = config.moving_avg

    def route(self, history):
        return self.gate(channel_batch(history.observed))

    def forward(self, history):
        gates, load = self.noisy_top_k_gating(channel_batch(history.observed), self.training)
        balance = self.cv_squared(gates.sum(0)) + self.cv_squared(load)
        seasonal, trend = causal_decomposition(self.revin(history), history.valid, self.kernel)
        components = torch.cat((channel_batch(seasonal), channel_batch(trend)), dim=2)
        dispatcher = SparseDispatcher(self.num_experts, gates)
        expert_outputs = []
        for expert, inputs in zip(self.experts, dispatcher.dispatch(components)):
            seasonal_values, trend_values = inputs.unbind(dim=-1)
            feature = expert.Linear_Seasonal(seasonal_values) + expert.Linear_Trend(trend_values)
            expert_outputs.append(feature.unsqueeze(-1))
        mixed = dispatcher.combine(expert_outputs)
        return mixed.view(*history.completeness.shape, -1), balance
