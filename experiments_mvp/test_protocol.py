"""Regression tests for history causality, damage isolation, and empty histories."""

import sys
import unittest
from types import SimpleNamespace

import torch

from data_protocol import LENGTH, TFB, corrupt, forward_fill, s1_impulses, uniform

sys.path.insert(0, str(TFB))
from ts_benchmark.baselines.duet.duet import MODEL_HYPER_PARAMS
from ts_benchmark.baselines.duet.models.robust_overlapping_duet import RobustOverlappingDUET
from ts_benchmark.baselines.duet.layers.overlapping_channels import ChannelAffinityAttention, OverlappingChannels, channel_affinity
from ts_benchmark.baselines.duet.layers.robust_temporal import prepare_history, screen_spikes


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

    def test_spike_screening_and_fill_are_causal(self):
        generator = torch.Generator().manual_seed(12)
        history = torch.randn(256, LENGTH, 4, generator=generator)
        origins = torch.arange(len(history)) + 100
        obs, mask = corrupt(history, origins, "S1", "test", torch.zeros(4, dtype=torch.bool),
                            torch.ones(4))
        injected = s1_impulses(origins, LENGTH, 4, torch.ones(4)).ne(0) & mask
        _, new_spikes = screen_spikes(obs, mask)
        _, old_spikes = screen_spikes(obs, mask, threshold=5.0)
        recall = new_spikes[injected].float().mean().item()
        old_recall = old_spikes[injected].float().mean().item()
        print(f"S1 synthetic injected-spike recall: v1={old_recall:.2%}, v2={recall:.2%}")
        self.assertGreater(recall, .55)
        self.assertGreater(recall - old_recall, .20)

        pivot = 50
        changed = obs.clone()
        changed[:, pivot:] += 100
        first = prepare_history(obs, mask)
        second = prepare_history(changed, mask)
        torch.testing.assert_close(first.valid[:, :pivot], second.valid[:, :pivot])
        torch.testing.assert_close(first.spectral_input[:, :pivot], second.spectral_input[:, :pivot])

    def test_scalar_statistics_and_standardized_forward_fill(self):
        values = torch.tensor([7., 2., 99., 4., 88.]).view(1, 5, 1)
        mask = torch.tensor([False, True, False, True, False]).view(1, 5, 1)
        history = prepare_history(values, mask, screen=False)
        torch.testing.assert_close(history.center, torch.tensor([[[3.]]]))
        expected = torch.tensor([0., -1., -1., 1., 1.]).view(1, 5, 1) / history.scale
        torch.testing.assert_close(history.standardized, expected)

    def test_tail_outage_disables_writes_and_keeps_full_reads(self):
        signal = torch.zeros(1, LENGTH, 3)
        signal[:, -24:, 1] = 2.
        signal[:, -24:, 2] = 4.
        mask = torch.ones_like(signal, dtype=torch.bool)
        mask[:, -48:, 0] = False
        history = prepare_history(signal, mask, screen=False)
        torch.testing.assert_close(history.tail_completeness, torch.tensor([[0., 1., 1.]]))
        temporal = torch.ones(1, 3, 8)
        full = OverlappingChannels(3, 8)
        with torch.no_grad():
            full.threshold_logits.fill_(-10)
            full.level_gain.fill_(1.)
        result = full(temporal, history)
        torch.testing.assert_close(result.write_reliability, torch.tensor([[0., 1., 1.]]))
        self.assertTrue((result.membership[0, 0] > 0).all())
        self.assertGreater(result.delta_center[0, 0, 0].item(), 0.)
        self.assertEqual(result.delta_center[0, 0, 1].item(), 0.)
        affinity = channel_affinity(result.membership, result.write_reliability)[0, 0]
        torch.testing.assert_close(affinity[:, 0], torch.tensor([1., 0., 0.]))
        self.assertGreater(affinity[0, 1].item(), 0.)

        full.mode = "coupled"
        coupled = full(temporal, history)
        self.assertFalse(coupled.membership[0, 0].any())
        self.assertEqual(coupled.delta_center[0, 0, 0].item(), 0.)

    def test_recovery_variants_feed_affinity_into_duet_transformer(self):
        config = SimpleNamespace(**dict(MODEL_HYPER_PARAMS, enc_in=3, seq_len=LENGTH,
                                        pred_len=8, d_model=16, d_ff=32))
        signal = torch.randn(2, LENGTH, 3, generator=torch.Generator().manual_seed(22))
        mask = torch.ones_like(signal, dtype=torch.bool)
        mask[:, -48:, 0] = False
        history = prepare_history(signal, mask, screen=False)

        for mode in ("softmax", "coupled", "full"):
            with self.subTest(mode=mode):
                model = RobustOverlappingDUET(config, mode).eval()
                seen = []

                def capture_mask(module, args, kwargs):
                    seen.append(kwargs["attn_mask"])

                with torch.no_grad():
                    hook = model.Channel_transformer.register_forward_pre_hook(
                        capture_mask, with_kwargs=True
                    )
                    try:
                        result = model(history)
                    finally:
                        hook.remove()
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0].shape, (2, 1, 3, 3))
                self.assertFalse(seen[0][:, :, 1:, 0].any())
                self.assertTrue((seen[0].diagonal(dim1=-1, dim2=-2) == 1).all())
                self.assertEqual(result.prediction.shape, (2, 8, 3))
                self.assertTrue(result.prediction.isfinite().all())

    def test_soft_affinity_attention_blocks_zero_writers(self):
        query = torch.zeros(1, 3, 1, 2)
        values = torch.tensor([10., 20., 30.]).reshape(1, 3, 1, 1)
        affinity = torch.tensor([[1., .5, 0.], [0., 1., 0.], [0., 0., 1.]]).view(1, 1, 3, 3)
        attention = ChannelAffinityAttention(attention_dropout=0, output_attention=True)
        attended, weights = attention(query, query, values, affinity)
        torch.testing.assert_close(weights[0, 0, 0], torch.tensor([2 / 3, 1 / 3, 0.]))
        self.assertEqual(attended[0, 1].item(), 20.)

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
        result = overlap(temporal, prepared)
        torch.testing.assert_close(result.temporal, overlap.norm(temporal))
        self.assertTrue(result.temporal.isfinite().all() and result.membership.isfinite().all())
        (result.temporal.square().mean() + result.regularization).backward()
        self.assertTrue(temporal.grad.isfinite().all())


if __name__ == "__main__":
    unittest.main()
