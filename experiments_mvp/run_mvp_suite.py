"""Train and evaluate the DUET damage matrix. Run from the repository root."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from data_protocol import HORIZON, LENGTH, SEED, TFB, corrupt, forward_fill, load_series, s1_impulses

sys.path.insert(0, str(TFB))
from ts_benchmark.baselines.duet.duet import MODEL_HYPER_PARAMS
from ts_benchmark.baselines.duet.models.duet_model import DUETModel
from ts_benchmark.baselines.duet.layers.robust_temporal import channel_batch, prepare_history, screen_spikes
from ts_benchmark.baselines.duet.models.robust_overlapping_duet import RobustOverlappingDUET


@dataclass(frozen=True)
class Trial:
    stage: int
    dataset: str
    scenario: str
    model: str
    noise: bool = False

    @property
    def key(self):
        suffix = "_noise" if self.noise else ""
        return f"{self.dataset}_{self.scenario}_{self.model}{suffix}"


def trial_matrix():
    benchmarks = ("ETTh1", "Weather")
    outages = [(name, "S2") for name in (*benchmarks, "AQShunyi")] + [("AQShunyi", "S3")]
    for name in benchmarks:
        yield Trial(0, name, "clean", "zero")
    for name, scenario in [(name, "S1") for name in benchmarks] + outages:
        for model in ("zero", "interp"):
            yield Trial(1, name, scenario, model)
    for name in benchmarks:
        for model in ("M1", "M2", "M3", "M4"):
            yield Trial(2, name, "S1", model)
    for name, scenario in outages:
        for model in ("M4", "softmax", "coupled", "full"):
            yield Trial(3, name, scenario, model)
    yield Trial(4, "Weather", "S2", "full", noise=True)


ALIGNMENT = {"M1": None, "M2": "representation", "M3": "output", "M4": "route",
             "softmax": "route", "coupled": "route", "full": "route"}
CHANNEL_MODES = {"softmax", "coupled", "full"}


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)


def model_config(trial, channels, args):
    etth1 = trial.dataset == "ETTh1"
    width = 512 if args.official else args.width
    feedforward = (512 if etth1 else 1024) if args.official else width * (1 if etth1 else 2)
    return dict(MODEL_HYPER_PARAMS, enc_in=channels, seq_len=LENGTH, pred_len=HORIZON,
                d_model=width, d_ff=feedforward, dropout=.1, e_layers=2, factor=3,
                fc_dropout=.1 if etth1 else .2, lr=.0005 if etth1 else .001,
                k=2, n_heads=8, patch_len=48, loss="MAE", norm=True, patience=5, CI=True)


def make_batch(series, trial, origins, phase, sigma):
    history = series.history(origins)
    obs, mask = corrupt(history, origins, trial.scenario, phase, series.outage, sigma)
    return history, obs, mask


def predict(model, trial, obs, mask):
    if trial.model in ALIGNMENT:
        prepared = prepare_history(obs, mask)
        output = model(prepared)
        return output.prediction, output.penalty, prepared, output

    baseline_input = forward_fill(obs, mask) if trial.model == "interp" else obs
    forecast, penalty = model(baseline_input)
    return forecast, penalty, baseline_input, None


def route_agreement(model, trial, clean, prepared, k):
    if trial.model in ALIGNMENT:
        teacher = model.cluster.route(prepare_history(clean, clean.isfinite(), screen=False))
        student = model.cluster.route(prepared)
    else:
        teacher = model.cluster.gate(channel_batch(clean))
        student = model.cluster.gate(channel_batch(prepared))
    teacher = teacher.topk(k, dim=-1).indices.sort(dim=-1).values
    student = student.topk(k, dim=-1).indices.sort(dim=-1).values
    return (teacher == student).all(dim=-1)


@torch.no_grad()
def evaluate(model, trial, series, origins, phase, batch_size, sigma, config):
    model.eval()
    error = torch.zeros(4, dtype=torch.float64, device=origins.device)
    target_count = outage_count = route_count = 0
    agreement = torch.zeros((), dtype=torch.int64, device=origins.device)
    membership_sum = None
    membership_examples = 0
    curve = None
    spikes = torch.zeros(3, dtype=torch.int64, device=origins.device)
    outage_channels = torch.where(series.outage)[0]
    for batch in origins.split(batch_size):
        clean, obs, mask = make_batch(series, trial, batch, phase, sigma)
        forecast, _, prepared, output = predict(model, trial, obs, mask)
        target = series.targets(batch)
        residual = forecast - target
        error[0] += residual.square().sum(dtype=torch.float64)
        error[1] += residual.abs().sum(dtype=torch.float64)
        target_count += residual.numel()
        if outage_channels.numel() and phase == "test":
            affected = residual.index_select(2, outage_channels)
            error[2] += affected.square().sum(dtype=torch.float64)
            error[3] += affected.abs().sum(dtype=torch.float64)
            outage_count += affected.numel()
        if trial.scenario == "S1" and phase == "test":
            matches = route_agreement(model, trial, clean, prepared, config.k)
            agreement += matches.sum()
            route_count += matches.numel()
            if trial.model == "M1":
                injected = s1_impulses(batch, *obs.shape[1:], sigma).ne(0) & mask
                detected = mask & ~prepared.valid
                _, previous = screen_spikes(obs, mask, threshold=5.0)
                spikes += torch.stack((injected.sum(), (detected & injected).sum(),
                                       (previous & injected).sum()))
        if trial.noise and phase == "test":
            membership = output.membership
            portion = membership.sum(dim=0, dtype=torch.float64)
            membership_sum = portion if membership_sum is None else membership_sum + portion
            membership_examples += membership.shape[0]
        if (curve is None and phase == "test" and trial.dataset == "Weather"
                and trial.scenario == "S2" and not trial.noise and trial.model in {"zero", "full"}):
            channel = int(outage_channels[0].item())
            scale = series.scaler.scale_[channel]
            mean = series.scaler.mean_[channel]
            curve = {
                "channel": series.columns[channel],
                "origin": int(batch[0].item()),
                "history": (clean[0, :, channel].cpu().numpy() * scale + mean).tolist(),
                "target": (target[0, :, channel].cpu().numpy() * scale + mean).tolist(),
                "forecast": (forecast[0, :, channel].cpu().numpy() * scale + mean).tolist(),
                "mask": mask[0, :, channel].cpu().tolist(),
                "delta_center": (float(output.delta_center[0, 0, channel]) * scale
                                 if output is not None else None),
            }
    mse, mae, outage_mse, outage_mae = error.cpu().tolist()
    if not math.isfinite(mse + mae):
        raise FloatingPointError(f"Nonfinite {phase} errors in {trial.key}")
    injected_count, detected_count, previous_count = spikes.cpu().tolist()
    return {
        "mse_norm": mse / target_count, "mae_norm": mae / target_count,
        "outage_mse_norm": outage_mse / outage_count if outage_count else None,
        "outage_mae_norm": outage_mae / outage_count if outage_count else None,
        "agreement_pct": 100 * agreement.item() / route_count if route_count else None,
        "target_count": target_count, "route_count": route_count,
        "visible_injected_spikes": injected_count if injected_count else None,
        "spike_recall_pct": 100 * detected_count / injected_count if injected_count else None,
        "spike_threshold5_recall_pct": 100 * previous_count / injected_count if injected_count else None,
    }, (
        (membership_sum / membership_examples).cpu().tolist() if membership_examples else None
    ), curve


def run_trial(trial, args, device, validation_only=False):
    seed(SEED)
    series = load_series(trial.dataset, trial.scenario, device, trial.noise)
    config = SimpleNamespace(**model_config(trial, len(series.columns), args))
    sigma = torch.as_tensor(series.scaler.var_**.5 / series.scaler.scale_,
                            dtype=torch.float32, device=device)
    robust = trial.model in ALIGNMENT
    model = (RobustOverlappingDUET(config, trial.model if trial.model in CHANNEL_MODES else "original")
             if robust else DUETModel(config)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    train_origins = series.split["train"][::args.train_stride]
    val_origins = series.split["validation"]
    test_origins = series.split["test"]
    generator = torch.Generator(device=device).manual_seed(SEED)
    epoch_log = []
    best = float("inf")
    best_epoch = None
    best_state = None

    print(f"{trial.key} | windows train={len(train_origins)} validation={len(val_origins)} "
          f"test={len(test_origins)}", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = torch.randperm(len(train_origins), generator=generator, device=device)
        batches = train_origins[order].split(args.batch_size)
        if len(batches) > 1 and len(batches[-1]) < args.batch_size:
            batches = batches[:-1]
        totals = torch.zeros(3, device=device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        started = perf_counter()
        for batch in batches:
            clean, obs, mask = make_batch(series, trial, batch, "train", sigma)
            optimizer.zero_grad(set_to_none=True)
            forecast, penalty, prepared, output = predict(model, trial, obs, mask)
            task_loss = F.l1_loss(forecast, series.targets(batch))
            mode = ALIGNMENT.get(trial.model)
            alignment = torch.zeros((), device=device)
            if mode:
                teacher = prepare_history(clean, clean.isfinite(), screen=False)
                alignment = model.alignment_loss(mode, output, prepared, teacher)
            (task_loss + penalty + args.alignment_weight * alignment).backward()
            optimizer.step()
            totals += torch.stack((task_loss.detach(), penalty.detach(), alignment.detach()))
        torch.cuda.synchronize()
        elapsed = perf_counter() - started
        peak = torch.cuda.max_memory_allocated() / 1e6
        train_mae, penalty_mean, align_mean = (totals / len(batches)).cpu().tolist()
        if not math.isfinite(train_mae + penalty_mean + align_mean):
            raise FloatingPointError(f"Nonfinite training loss in {trial.key}")

        with torch.random.fork_rng(devices=[device.index]):
            torch.manual_seed(SEED + 2)
            validation, _, _ = evaluate(model, trial, series, val_origins, "validation",
                                        args.batch_size, sigma, config)
        val_mae = validation["mae_norm"]
        if val_mae < best:
            best, best_epoch = val_mae, epoch
            best_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        record = dict(epoch=epoch, updates=len(batches), train_mae_norm=train_mae,
                      training_penalty=penalty_mean, alignment_loss=align_mean,
                      validation_mae_norm=val_mae, validation_mse_norm=validation["mse_norm"],
                      epoch_seconds=elapsed, peak_train_vram_mb=peak,
                      lr=optimizer.param_groups[0]["lr"])
        epoch_log.append(record)
        print(f"{trial.key} | epoch {epoch} | {json.dumps(record)}", flush=True)
        if epoch - best_epoch >= config.patience:
            break
        for group in optimizer.param_groups:
            group["lr"] = config.lr * .9 ** max(0, epoch - 3)

    if validation_only:
        return dict(validation_mae_norm=best, best_epoch=best_epoch, epochs=epoch_log)
    model.load_state_dict(best_state)
    torch.manual_seed(SEED + 3)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    test, membership, curve = evaluate(model, trial, series, test_origins, "test",
                                       args.batch_size, sigma, config)
    torch.cuda.synchronize()
    test_seconds = perf_counter() - started
    result = dict(
        model=trial.model, stage=trial.stage, dataset=trial.dataset, scenario=trial.scenario,
        noise=trial.noise, seed=SEED, seq_len=LENGTH, horizon=HORIZON,
        train_end=series.train_end, validation_end=series.validation_end,
        candidate_train=series.candidate_counts["train"],
        candidate_validation=series.candidate_counts["validation"],
        candidate_test=series.candidate_counts["test"], train_windows=len(train_origins),
        validation_windows=len(val_origins), test_windows=len(test_origins),
        outage_channels=";".join(c for c, is_out in zip(series.columns, series.outage.tolist()) if is_out),
        epochs=len(epoch_log), best_epoch=best_epoch, validation_mae_norm=best,
        alignment_weight=args.alignment_weight if ALIGNMENT.get(trial.model) else None,
        train_epoch_seconds=sum(row["epoch_seconds"] for row in epoch_log) / len(epoch_log),
        peak_train_vram_mb=max(row["peak_train_vram_mb"] for row in epoch_log),
        peak_test_vram_mb=torch.cuda.max_memory_allocated() / 1e6, test_seconds=test_seconds,
        **test,
    )
    print(f"{trial.key} | TEST | {json.dumps(result)}", flush=True)
    return dict(result=result, config=vars(config), epochs=epoch_log, membership=membership,
                channels=series.columns, curve=curve)


def atomic_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False),
                         encoding="utf-8")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path(__file__).parent / "runs" / "v2_fixed")
    parser.add_argument("--stages", nargs="+", type=int, choices=range(5), default=list(range(5)))
    parser.add_argument("--trial", choices=[trial.key for trial in trial_matrix()])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--train-stride", type=int)
    parser.add_argument("--official", action="store_true", help="Use the official DUET backbone, batch size and window stride")
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--alignment-weight", type=float, help="Override validation selection")
    parser.add_argument("--tuning-epochs", type=int, default=5)
    args = parser.parse_args()
    for name, mvp, official in (("epochs", 20, 20), ("batch_size", 64, 32),
                                ("train_stride", 8, 1)):
        if getattr(args, name) is None:
            setattr(args, name, official if args.official else mvp)
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.width < 8 or args.width % 8:
        parser.error("--width must be positive and divisible by 8")
    if args.alignment_weight is not None and not .02 <= args.alignment_weight <= .05:
        parser.error("--alignment-weight must be in [0.02, 0.05]")
    if args.tuning_epochs < 1:
        parser.error("--tuning-epochs must be positive")
    return args


def tune_alignment(args, device):
    """Choose one shared weight using only ETTh1 and Weather S1 validation MAE."""
    path = args.run_dir / "alignment_selection.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["selected_weight"]
    candidates = []
    for weight in (.02, .035, .05):
        options = argparse.Namespace(**vars(args))
        options.epochs = min(args.tuning_epochs, args.epochs)
        options.alignment_weight = weight
        runs = {}
        for dataset in ("ETTh1", "Weather"):
            trial = Trial(2, dataset, "S1", "M4")
            cache = args.run_dir / f"validation_{dataset}_{weight:.3f}.json"
            print(f"Validation selection | {dataset} | alignment_weight={weight}", flush=True)
            if cache.exists():
                runs[dataset] = json.loads(cache.read_text(encoding="utf-8"))
            else:
                runs[dataset] = run_trial(trial, options, device, validation_only=True)
                atomic_json(cache, runs[dataset])
        average = sum(result["validation_mae_norm"] for result in runs.values()) / len(runs)
        candidates.append(dict(weight=weight, mean_validation_mae_norm=average, datasets=runs))
    selected = min(candidates, key=lambda candidate: candidate["mean_validation_mae_norm"])
    atomic_json(path, dict(selected_weight=selected["weight"], candidates=candidates))
    print(f"Selected alignment weight | {selected['weight']} | validation MAE "
          f"{selected['mean_validation_mae_norm']}", flush=True)
    return selected["weight"]


def main():
    args = parse_args()
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is required for this experiment")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    info = {
        "gpu": torch.cuda.get_device_name(0), "gpu_capacity_mb": torch.cuda.get_device_properties(0).total_memory / 1e6,
        "cuda": torch.version.cuda, "compute_capability": list(torch.cuda.get_device_capability(0)),
        "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "python": platform.python_version(), "os": platform.platform(),
        "driver": subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version",
                                            "--format=csv,noheader"], text=True).splitlines()[0],
        "precision": "FP32 (high matmul precision)", "seed": SEED, "protocol_version": 2,
        "options": {name: getattr(args, name) for name in
                    ("epochs", "batch_size", "train_stride", "width", "alignment_weight", "official", "tuning_epochs")},
    }
    metadata_path = args.run_dir / "metadata.json"
    if metadata_path.exists() and json.loads(metadata_path.read_text(encoding="utf-8")) != info:
        raise ValueError("Run directory contains a different environment or configuration")
    atomic_json(metadata_path, info)
    selected_weight = args.alignment_weight
    for trial in trial_matrix():
        if trial.stage not in args.stages or (args.trial and trial.key != args.trial):
            continue
        path = args.run_dir / f"{trial.key}.json"
        if path.exists():
            print(f"{trial.key} | already complete", flush=True)
            continue
        if ALIGNMENT.get(trial.model) and selected_weight is None:
            selected_weight = tune_alignment(args, device)
        options = argparse.Namespace(**vars(args))
        options.alignment_weight = selected_weight if ALIGNMENT.get(trial.model) else 0.0
        atomic_json(path, run_trial(trial, options, device))


if __name__ == "__main__":
    main()
