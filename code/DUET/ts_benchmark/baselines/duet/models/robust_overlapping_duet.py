"""DUET backbone with a robust temporal cluster and optional channel recovery."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .duet_model import DUETModel
from ..layers.overlapping_channels import OverlappingChannels
from ..layers.robust_temporal import RobustTemporalCluster


@dataclass
class Forecast:
    prediction: torch.Tensor
    penalty: torch.Tensor
    temporal: torch.Tensor
    membership: torch.Tensor | None


class RobustOverlappingDUET(DUETModel):
    def __init__(self, config, channel_mode="original"):
        if not config.CI:
            raise ValueError("The robust temporal cluster requires channel-independent experts")
        super().__init__(config)
        self.cluster = RobustTemporalCluster(config)
        self.recovery = None
        if channel_mode != "original":
            self.recovery = OverlappingChannels(config.enc_in, config.d_model, mode=channel_mode)
            del self.Channel_transformer
            del self.mask_generator

    def forward(self, history):
        temporal, penalty = self.cluster(history)
        membership = None
        feature = temporal
        if self.recovery is not None:
            feature, regularization, membership = self.recovery(temporal, history)
            penalty = penalty + regularization
        elif self.n_vars > 1:
            mask = self.mask_generator(history.spectral_input.transpose(1, 2))
            feature, _ = self.Channel_transformer(temporal, attn_mask=mask)
        prediction = self.linear_head(feature).transpose(1, 2)
        return Forecast(self.cluster.revin.denormalize(prediction, history), penalty,
                        temporal, membership)

    def alignment_loss(self, mode, student, corrupt, clean, temperature=1.0):
        if mode == "route":
            with torch.no_grad():
                teacher_prob = (self.cluster.route(clean) / temperature).softmax(dim=-1)
            student_log_prob = (self.cluster.route(corrupt) / temperature).log_softmax(dim=-1)
            return F.kl_div(student_log_prob, teacher_prob, reduction="batchmean") * temperature**2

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
