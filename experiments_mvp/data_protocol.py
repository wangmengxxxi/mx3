"""TFB rolling origins and deterministic, history-only sensor corruption."""

from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch

ROOT = Path(__file__).resolve().parents[1]
TFB = ROOT / "code" / "DUET"
CONFIG = TFB / "config" / "rolling_forecast_config.json"
RAW = ROOT / "datasets" / "raw_csv"
LENGTH = HORIZON = 96
SEED = 2021


@dataclass
class Series:
    columns: list
    values: torch.Tensor
    scaler: StandardScaler
    split: dict
    outage: torch.Tensor
    train_end: int
    validation_end: int
    candidate_counts: dict

    def history(self, origins):
        return self.values[origins[:, None] - torch.arange(
            LENGTH, 0, -1, device=origins.device
        )]

    def targets(self, origins):
        return self.values[origins[:, None] + torch.arange(HORIZON, device=origins.device)]


def load_series(name, scenario, device, noise_channels=False):
    strategy = json.loads(CONFIG.read_text())["evaluation_config"]["strategy_args"]
    source_name = "AQShunyi_with_real_NaN" if name == "AQShunyi" else name
    frame = pd.read_csv(RAW / f"{source_name}.csv").set_index("date")
    timestamps = pd.to_datetime(frame.index)
    # Preserve duplicate timestamps in the source row order, as TFB does.
    if timestamps.hasnans or not timestamps.is_monotonic_increasing:
        raise ValueError(f"Invalid time index for {name}")
    if noise_channels:
        rng = np.random.default_rng(SEED + 1)
        frame[["Noise_1", "Noise_2"]] = rng.standard_normal((len(frame), 2))
    values = frame.to_numpy(dtype=np.float64)
    channels = values.shape[1]
    observed = np.isfinite(values)
    if name != "AQShunyi" and not observed.all():
        raise ValueError(f"Unexpected nonfinite source data in {name}")
    values[~observed] = np.nan
    validation_end = int(len(values) * strategy["tv_ratio"])
    ratios = strategy["train_ratio_in_tv"]
    train_end = int(validation_end * ratios.get(f"{name}.csv", ratios["__default__"]))
    scaler = StandardScaler().fit(values[:train_end])
    if not np.isfinite(scaler.scale_).all():
        raise ValueError(f"Missing a channel's training statistics in {name}")

    stride = strategy["stride"]
    last = len(values) - HORIZON
    split = {
        "train": np.arange(LENGTH, train_end - HORIZON + 1),
        "validation": np.arange(train_end, validation_end - HORIZON + 1),
        "test": np.arange(validation_end, last + 1, stride),
    }
    if split["test"][-1] != last:
        split["test"] = np.append(split["test"], last)
    split["test"] = split["test"][:strategy["num_rollings"]]
    candidate_counts = {key: len(origins) for key, origins in split.items()}
    if not observed.all():
        # Keep real labels only. The TFB origins and all 96 time steps stay intact.
        complete_target = np.lib.stride_tricks.sliding_window_view(
            observed.all(axis=1), HORIZON
        ).all(axis=1)
        split = {key: origins[complete_target[origins]] for key, origins in split.items()}
        if not all(len(origins) for origins in split.values()):
            raise ValueError(f"No complete forecast targets in a split of {name}")

    outage = np.zeros(channels, dtype=bool)
    rng = np.random.default_rng(SEED)
    if scenario == "S2":
        # Preserve the same physical outages when adding diagnostic noise channels.
        physical_channels = channels - 2 if noise_channels else channels
        count = max(1, round(physical_channels * .3))
        outage[rng.choice(physical_channels, size=count, replace=False)] = True
    if scenario == "S3":
        if name != "AQShunyi":
            raise ValueError("S3 requires AQShunyi's recorded missing observations")
        outage[frame.columns.get_indexer(["PM2.5", "TEMP"])] = True
    return Series(
        list(frame.columns), torch.as_tensor(scaler.transform(values), dtype=torch.float32,
                                            device=device),
        scaler, {key: torch.as_tensor(origins, device=device) for key, origins in split.items()},
        torch.as_tensor(outage, device=device), train_end, validation_end, candidate_counts,
    )


def uniform(origins, length, channels, stream):
    """Index-keyed uniform draws, invariant to batch ordering and size."""
    device = origins.device
    offsets = torch.arange(length * channels, dtype=torch.int32, device=device)
    key = origins.int()[:, None] * (length * channels) + offsets[None]
    key = key + (SEED + stream) * 104729
    key = (key ^ (key >> 16)) * 0x45D9F3B
    key = (key ^ (key >> 16)) * 0x45D9F3B
    key = key ^ (key >> 16)
    return ((key & 0xFFFFFF).float() / 2**24).view(-1, length, channels)


def s1_impulses(origins, length, channels, sigma):
    draw = uniform(origins, length, channels, 2)
    return ((draw < .04).float() - (draw >= .96).float()) * (4 * sigma)


def corrupt(history, origins, scenario, phase, outage, sigma):
    """Input-only transform with no target argument. History is in train-scale units."""
    mask = torch.isfinite(history)
    observed = torch.where(mask, history, 0.0)
    if scenario == "S1":
        missing = uniform(origins, *history.shape[1:], 1) < .30
        observed = observed + s1_impulses(origins, *history.shape[1:], sigma)
        mask = mask & ~missing
    elif scenario == "S2":
        random_missing = uniform(origins, *history.shape[1:], 3) < .10
        tail = torch.arange(LENGTH, device=history.device) >= 48
        mask = mask & ~(random_missing & ~outage) & ~(tail[:, None] & outage)
    elif scenario == "S3" and phase == "test":
        tail = torch.arange(LENGTH, device=history.device) >= 72
        mask = mask & ~(tail[:, None] & outage)
    return observed.masked_fill(~mask, 0.0), mask


def forward_fill(x, mask):
    """Causal zero-order interpolation with zero fallback before the first observation."""
    times = torch.arange(x.shape[1], device=x.device)[None, :, None]
    last = torch.where(mask, times, 0).cummax(dim=1).values
    return x.gather(1, last)
