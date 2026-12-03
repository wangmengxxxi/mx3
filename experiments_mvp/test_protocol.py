"""Regression tests for history causality, damage isolation, and empty histories."""

import sys
import unittest

import torch

from data_protocol import LENGTH, TFB, corrupt, forward_fill, uniform

sys.path.insert(0, str(TFB))
from ts_benchmark.baselines.duet.layers.overlapping_channels import OverlappingChannels
from ts_benchmark.baselines.duet.layers.robust_temporal import causal_decomposition, prepare_history, screen_spikes


class ProtocolTests(unittest.TestCase):
    def test_corruption_is_batch_independent(self):
        origins = torch.tensor([100, 500, 1200])
        history = torch.ones(3, LENGTH, 7)
        snapshot = history.clone()
        for scenario in ("S1", "S2", "S3"):
            with self.subTest(scenario=scenario):
                outage = torch.tensor([True, False, False, True, False, False, False])
                sigma = torch.ones(7)
                obs, mask = corrupt(history, origins, scenario, "test", outage, sigma)
                for index in range(len(origins)):
                    obs_solo, mask_solo = corrupt(history[index:index + 1],
                                                  origins[index:index + 1],
                                                  scenario, "test", outage, sigma)
                    torch.testing.assert_close(obs[index], obs_solo[0])
                    torch.testing.assert_close(mask[index], mask_solo[0])
                self.assertTrue(torch.all(obs[~mask] == 0))
                if scenario != "S1":
                    tail = 48 if scenario == "S2" else 24
                    self.assertFalse(mask[:, -tail:, outage].any())
                    self.assertTrue(mask[:, :-tail, outage].all())
        torch.testing.assert_close(history, snapshot)

    def test_prefix_features_do_not_change_when_future_history_changes(self):
        generator = torch.Generator().manual_seed(12)
        history = torch.randn(2, LENGTH, 4, generator=generator)
        mask = uniform(torch.tensor([100, 200]), LENGTH, 4, 1) > .3
        pivot = 50
        changed = history.clone()
        changed[:, pivot:] += 100
        first, _ = screen_spikes(history, mask)
        second, _ = screen_spikes(changed, mask)
        torch.testing.assert_close(first[:, :pivot], second[:, :pivot])
        left, right = prepare_history(history, mask), prepare_history(changed, mask)
        for a, b in ((left.standardized, right.standardized),
                     (left.spectral_input, right.spectral_input)):
            torch.testing.assert_close(a[:, :pivot], b[:, :pivot])
        a = causal_decomposition(left.standardized, left.valid, 25)
        b = causal_decomposition(right.standardized, right.valid, 25)
        for first, second in zip(a, b, strict=True):
            torch.testing.assert_close(first[:, :pivot], second[:, :pivot])

    def test_empty_history_and_no_writes(self):
        signal = torch.zeros(2, LENGTH, 3)
        mask = torch.zeros_like(signal, dtype=torch.bool)
        prepared = prepare_history(signal, mask)
        self.assertFalse(prepared.valid.any())
        torch.testing.assert_close(prepared.center, torch.zeros(2, 1, 3))
        torch.testing.assert_close(prepared.scale, torch.ones(2, 1, 3))
        torch.testing.assert_close(prepared.completeness, torch.zeros(2, 3))
        torch.testing.assert_close(forward_fill(signal, mask), signal)
        temporal = torch.randn(2, 3, 8, requires_grad=True)
        overlap = OverlappingChannels(3, 8)
        result, loss, membership = overlap(temporal, prepared)
        torch.testing.assert_close(result, overlap.norm(temporal))
        self.assertTrue(result.isfinite().all() and membership.isfinite().all())
        (result.square().mean() + loss).backward()
        self.assertTrue(temporal.grad.isfinite().all())


if __name__ == "__main__":
    unittest.main()
