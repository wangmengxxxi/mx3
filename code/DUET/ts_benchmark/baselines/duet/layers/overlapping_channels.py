"""Possibilistic channel membership and reliability-weighted peer recovery."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from ..utils.masked_attention import FullAttention


@dataclass
class ChannelRecovery:
    temporal: torch.Tensor
    membership: torch.Tensor
    write_reliability: torch.Tensor
    delta_center: torch.Tensor
    regularization: torch.Tensor


def channel_affinity(membership, write_reliability):
    """Project memberships to query-to-writer affinity and preserve every self-link."""
    affinity = (membership @ membership.transpose(1, 2)) * write_reliability.unsqueeze(1)
    diagonal = torch.eye(membership.shape[1], device=membership.device, dtype=torch.bool)
    return affinity.clamp(0.0, 1.0).masked_fill(diagonal, 1.0).unsqueeze(1)


class ChannelAffinityAttention(FullAttention):
    """Apply the channel affinities as softmax priors with exact zero blocking."""

    def forward(self, queries, keys, values, attn_mask, tau=None, delta=None):
        scale = self.scale or 1.0 / sqrt(queries.shape[-1])
        scores = torch.einsum("blhe,bshe->bhls", queries, keys) * scale
        bias = attn_mask.clamp_min(torch.finfo(scores.dtype).tiny).log()
        bias = bias.masked_fill(attn_mask == 0, -torch.inf)
        attention = self.dropout((scores + bias).softmax(dim=-1))
        output = torch.einsum("bhls,bshd->blhd", attention, values).contiguous()
        return output, attention if self.output_attention else None


class OverlappingChannels(nn.Module):
    def __init__(self, channels, feature_size, clusters=4, mode="full", temperature=.25):
        super().__init__()
        if mode not in {"softmax", "coupled", "full"}:
            raise ValueError(f"Invalid channel clustering mode {mode}")
        self.mode = mode
        self.temperature = temperature
        width = 64
        self.identity = nn.Parameter(F.normalize(torch.randn(channels, width), dim=-1))
        self.prototypes = nn.Parameter(torch.empty(clusters, width))
        nn.init.orthogonal_(self.prototypes)
        self.threshold_logits = nn.Parameter(torch.full((clusters,), .5))
        self.level_gain = nn.Parameter(torch.zeros(channels))
        self.local = nn.Linear(feature_size + 2, width)
        self.peer_projection = nn.Linear(feature_size, feature_size, bias=False)
        self.norm = nn.LayerNorm(feature_size)
        self.register_buffer("identity_matrix", torch.eye(clusters))

    def forward(self, temporal, history):
        tail = history.tail_completeness
        local = torch.cat((temporal, history.center.transpose(1, 2),
                           history.scale.log().transpose(1, 2)), dim=-1)
        local = torch.tanh(self.local(local))
        prior = self.identity.unsqueeze(0)
        read = torch.lerp(prior, local, tail.unsqueeze(-1))
        prototypes = F.normalize(self.prototypes, dim=-1)
        logits = F.normalize(read, dim=-1) @ prototypes.T / self.temperature
        reliability = tail.square() * (1.0 - history.anomaly).square()

        if self.mode == "softmax":
            membership = logits.softmax(dim=-1)
        else:
            affinity = logits.sigmoid()
            threshold = self.threshold_logits.sigmoid()
            membership = (affinity - threshold).relu()

        weights = reliability.unsqueeze(-1) * membership
        if self.mode == "coupled":
            membership = membership * reliability.unsqueeze(-1)

        cluster_support = weights.sum(dim=1)
        writers = weights.transpose(1, 2) / cluster_support.unsqueeze(-1).clamp_min(1e-6)
        readable = membership * (cluster_support > 1e-6).unsqueeze(1)
        read_sum = readable.sum(dim=-1, keepdim=True)
        readers = readable / read_sum.clamp_min(1e-6)
        blend = (1 - tail.unsqueeze(-1)) * (read_sum > 0)
        if self.mode == "coupled":
            blend = blend * reliability.unsqueeze(-1)
        peers = readers @ (writers @ temporal)
        recovered = torch.lerp(temporal, self.peer_projection(peers), blend)

        peer_level = readers @ (writers @ history.level_diff.unsqueeze(-1))
        delta_center = (blend * self.level_gain[None, :, None] * peer_level).transpose(1, 2)
        delta_center = delta_center * history.scale

        orthogonality = (prototypes @ prototypes.T - self.identity_matrix).square().sum()
        regularization = .01 * orthogonality
        if self.mode != "softmax":
            regularization = regularization + .002 * membership.mean()
        return ChannelRecovery(self.norm(recovered), membership, reliability, delta_center,
                               regularization)
