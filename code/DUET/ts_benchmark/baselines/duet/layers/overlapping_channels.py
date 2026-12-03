"""Possibilistic channel membership and reliability-weighted peer recovery."""

import torch
from torch import nn
from torch.nn import functional as F


class OverlappingChannels(nn.Module):
    def __init__(self, channels, feature_size, clusters=4, mode="full", temperature=.25):
        super().__init__()
        if mode not in {"softmax", "coupled", "full"}:
            raise ValueError(f"Invalid channel clustering mode {mode}")
        self.mode = mode
        self.temperature = temperature
        width = 16
        self.identity = nn.Parameter(F.normalize(torch.randn(channels, width), dim=-1))
        self.prototypes = nn.Parameter(torch.empty(clusters, width))
        nn.init.orthogonal_(self.prototypes)
        self.threshold_logits = nn.Parameter(torch.zeros(clusters))
        self.local = nn.Linear(feature_size + 2, width)
        self.peer_projection = nn.Linear(feature_size, feature_size, bias=False)
        self.norm = nn.LayerNorm(feature_size)
        self.register_buffer("identity_matrix", torch.eye(clusters))

    def forward(self, temporal, history):
        completeness = history.completeness
        local = torch.cat((temporal, history.center.transpose(1, 2),
                           history.scale.log().transpose(1, 2)), dim=-1)
        local = torch.tanh(self.local(local))
        prior = self.identity.unsqueeze(0)
        read = torch.lerp(prior, local, completeness.unsqueeze(-1))
        prototypes = F.normalize(self.prototypes, dim=-1)
        logits = F.normalize(read, dim=-1) @ prototypes.T / self.temperature
        reliability = completeness.square() * (1.0 - history.anomaly).square()

        if self.mode == "softmax":
            membership = logits.softmax(dim=-1)
        else:
            affinity = logits.sigmoid()
            threshold = self.threshold_logits.sigmoid()
            membership = (affinity - threshold).relu()

        # Compute writer weights before applying the shared read gate in the coupled ablation.
        weights = reliability.unsqueeze(-1) * membership
        if self.mode == "coupled":
            membership = weights
        cluster_support = weights.sum(dim=1)
        pooled = (weights.transpose(1, 2) @ temporal) / cluster_support.unsqueeze(-1).clamp_min(1e-6)
        readable = membership * (cluster_support > 1e-6).unsqueeze(1)
        # Preserve membership strength after normalization and attenuate unsupported clusters.
        strength = readable.sum(dim=-1, keepdim=True)
        peer = (readable @ pooled) / strength.clamp_min(1e-6)
        read_gate = (readable.detach().amax(dim=-1, keepdim=True) > 0).to(temporal.dtype)
        if self.mode == "coupled":
            read_gate = read_gate * reliability.unsqueeze(-1)
        recovered = torch.lerp(temporal, self.peer_projection(peer),
                                (1 - completeness.unsqueeze(-1)) * read_gate)
        orthogonality = (prototypes @ prototypes.T - self.identity_matrix).square().sum()
        regularization = .01 * orthogonality
        if self.mode != "softmax":
            # Sparse memberships plus a smooth lower bound on supported cluster usage.
            usage = (affinity * reliability.unsqueeze(-1)).mean(dim=(0, 1))
            regularization = regularization + .005 * membership.mean()
            regularization = regularization + .01 * (.06 - usage).relu().square().mean()
        return self.norm(recovered), regularization, membership
