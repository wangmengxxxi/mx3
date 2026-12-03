"""DUET backbone with a robust temporal cluster and optional channel recovery."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .duet_model import DUETModel
from ..layers.overlapping_channels import (
    ChannelAffinityAttention,
    OverlappingChannels,
    channel_affinity,
)
from ..layers.robust_temporal import RobustTemporalCluster


@dataclass
class Forecast:
    prediction: torch.Tensor
    penalty: torch.Tensor
    temporal: torch.Tensor
    membership: torch.Tensor | None
    delta_center: torch.Tensor | None


class RobustOverlappingDUET(DUETModel):
    def __init__(self, config, channel_mode="original"):
        if not config.CI:
            raise ValueError("The robust temporal cluster requires channel-independent experts")
        super().__init__(config)
        self.cluster = RobustTemporalCluster(config)
        self.recovery = None
        if channel_mode != "original":
            self.recovery = OverlappingChannels(config.enc_in, config.d_model, mode=channel_mode)
            for layer in self.Channel_transformer.attn_layers:
                layer.attention.inner_attention = ChannelAffinityAttention(
                    attention_dropout=config.dropout, output_attention=config.output_attention
                )

    def forward(self, history):
        temporal, penalty = self.cluster(history)
        membership = None
        delta_center = None
        feature = temporal
        if self.recovery is not None:
            recovery = self.recovery(temporal, history)
            membership = recovery.membership
            delta_center = recovery.delta_center
            penalty = penalty + recovery.regularization
            mask = channel_affinity(membership, recovery.write_reliability)
            feature, _ = self.Channel_transformer(recovery.temporal, attn_mask=mask)
        elif self.n_vars > 1:
            mask = self.mask_generator(history.spectral_input.transpose(1, 2))
            feature, _ = self.Channel_transformer(temporal, attn_mask=mask)
        prediction = self.linear_head(feature).transpose(1, 2)
        offset = delta_center if delta_center is not None else 0.0
        prediction = self.cluster.revin.denormalize(prediction, history, offset)
        return Forecast(prediction, penalty, temporal, membership, delta_center)

    def alignment_loss(self, mode, student, corrupt, clean, temperature=2.0):
        if mode == "route":
            with torch.no_grad():
                teacher_prob = (self.cluster.route(clean) / temperature).softmax(dim=-1)
            student_log_prob = (self.cluster.route(corrupt) / temperature).log_softmax(dim=-1)
            channel_kl = F.kl_div(student_log_prob, teacher_prob, reduction="none").sum(-1)
            weights = corrupt.completeness.detach().reshape(-1)
            return (channel_kl * weights).mean() * temperature**2

        self.eval()
        try:
            with torch.no_grad():
                teacher = self(clean)
        finally:
            self.train()
        if mode == "representation":
            return F.mse_loss(student.temporal, teacher.temporal)
        if mode == "output":
            return F.mse_loss(student.prediction, teacher.prediction)
        raise ValueError(f"Unknown alignment mode {mode}")
