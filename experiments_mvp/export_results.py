"""Publish measured trial records, source data for figures and the MVP report."""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
MODELS = {"zero": "Original DUET", "interp": "Forward fill + DUET", "M1": "M1",
          "M2": "M2 · Representation", "M3": "M3 · Output", "M4": "M4 · Soft routing",
          "softmax": "Row-softmax CCM", "coupled": "Coupled overlap", "full": "Full model"}
V1_COMMIT = "4ad5629fa870a3bd65720bc701b6e358542b18e5"
BLUE, ORANGE, INK, GRID = "#1a6c95", "#ba512a", "#243248", "#dce4eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                     "axes.titleweight": "bold", "savefig.facecolor": "white"})


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, name):
    fig.savefig(ROOT / "figures" / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_membership(run):
    membership = np.array(run["membership"])
    names = run["channels"]
    columns = [f"Cluster {i + 1}" for i in range(membership.shape[1])]
    plot_data = [{"channel": name, **dict(zip(columns, row, strict=True))}
                 for name, row in zip(names, membership, strict=True)]
    write_csv(ROOT / "tables" / "weather_membership.csv", plot_data)
    fig, ax = plt.subplots(figsize=(6.1, 8.0), layout="constrained")
    heat = ax.imshow(membership, vmin=0, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    labels = {
        "SWDR (W/m�)": "SWDR (W/m²)",
        "PAR (�mol/m�/s)": "PAR (µmol/m²/s)",
        "max. PAR (�mol/m�/s)": "max. PAR (µmol/m²/s)",
    }
    ax.set_yticks(range(len(names)), [labels.get(name, name) for name in names])
    ax.tick_params(length=0, pad=5)
    for label in ax.get_yticklabels()[-2:]:
        label.set_color(ORANGE)
        label.set_weight("bold")
    ax.axhline(len(names) - 2.5, color="white", linewidth=1.0)
    ax.set_title("Weather channel memberships", loc="left", pad=12)
    fig.colorbar(heat, ax=ax, shrink=.76, label="Mean test membership")
    save(fig, "fig1_overlapping_membership_heatmap")


def plot_routing(results):
    ids = ("zero", "M2", "M4")
    labels = ["Original DUET", "Representation\nalignment", "Soft routing\nalignment"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.8), sharey=True, layout="constrained")
    for name, ax in zip(("ETTh1", "Weather"), axes, strict=True):
        rows = [results[(name, "S1", identifier)] for identifier in ids]
        numbers = [row["agreement_pct"] for row in rows]
        mse = [row["mse_norm"] for row in rows]
        x = np.arange(len(ids))
        bars = ax.bar(x - .12, numbers, width=.44, color=BLUE)
        ax.bar_label(bars, fmt="%.1f", padding=-20, fontsize=8, color="white")
        ax.set_ylim(0, 110)
        ax.set_xlim(-.51, 2.55)
        ax.set_xticks(x, labels, fontsize=8)
        ax.set_title(name, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, linewidth=.7)
        right = ax.twinx()
        right.plot(x + .18, mse, color=ORANGE, marker="o", markersize=5, linewidth=1.3)
        right.set_ylim(0, max(mse) * 1.26)
        right.tick_params(axis="y", colors=ORANGE)
        for index, value in enumerate(mse):
            right.annotate(f"{value:.3f}", (index + .18, value), xytext=(5, 6),
                           textcoords="offset points", ha="left", color=ORANGE, fontsize=8,
                           bbox={"facecolor": "white", "edgecolor": "none", "pad": .8})
        right.set_ylabel("Normalized MSE", color=ORANGE)
    axes[0].set_ylabel("Exact Top-2 agreement (%)", color=BLUE)
    fig.suptitle("Temporal routing under short compound damage (S1)", weight="bold")
    save(fig, "fig2_routing_consistency_bar")


def match_curves(*curves):
    for key in ("channel", "origin", "history", "target", "mask"):
        if any(curve[key] != curves[0][key] for curve in curves[1:]):
            raise ValueError(f"Unmatched forecast example for {key}")


def plot_curve(original, full, previous):
    a, b, v1 = original["curve"], full["curve"], previous["curve"]
    match_curves(a, b, v1)
    n = len(a["history"])
    h = len(a["target"])
    steps = np.arange(-n, h)
    write_csv(ROOT / "tables" / "weather_outage_example.csv", [
        {"origin": a["origin"], "channel": a["channel"], "step": int(step),
         "actual": (a["history"] + a["target"])[i],
         "observed": a["mask"][i] if step < 0 else "",
         "duet": a["forecast"][step] if step >= 0 else "",
         "full_v1": v1["forecast"][step] if step >= 0 else "",
         "full": b["forecast"][step] if step >= 0 else "",
         "delta_center": b["delta_center"] if step >= 0 else ""}
        for i, step in enumerate(steps)
    ])
    fig, ax = plt.subplots(figsize=(8.4, 3.5), layout="constrained")
    ax.axvspan(-48, 0, color="#edf0f4", zorder=0)
    ax.axvline(0, linewidth=.9, color="#7a8795", linestyle="--")
    ax.plot(steps, a["history"] + a["target"], label="Actual", color=INK, linewidth=1.2)
    ax.plot(range(h), a["forecast"], label="Original DUET", color=ORANGE, linewidth=1.45)
    ax.plot(range(h), v1["forecast"], label="Full model v1", color="#737887",
            linewidth=1.15, linestyle="--")
    ax.plot(range(h), b["forecast"], label="Full model v2", color=BLUE, linewidth=1.45)
    ax.annotate("48 steps missing", xy=(-24, 1), xycoords=("data", "axes fraction"),
                xytext=(0, -8), textcoords="offset points", ha="center", va="top", color=INK)
    ax.set_xlim(-n, h - 1)
    ax.margins(y=.19)
    ax.set_xlabel("Steps from forecast origin")
    ax.set_ylabel(a["channel"])
    ax.set_title("Weather forecast after a sensor outage (S2)", loc="left")
    ax.grid(axis="y", color=GRID, linewidth=.7)
    ax.legend(loc="lower left", frameon=False, ncol=4)
    save(fig, "fig3_block_missing_forecast_curve")


def metric(value, places=4):
    return "—" if value is None else f"{value:.{places}f}"


def markdown_table(rows, fields):
    header = "| " + " | ".join(label for key, label in fields) + " |"
    rule = "| " + " | ".join("---" for _ in fields) + " |"
    formatted = [header, rule]
    for row in rows:
        values = [metric(row[key]) if isinstance(row[key], float) or row[key] is None else str(row[key])
                  for key, _ in fields]
        formatted.append("| " + " | ".join(values) + " |")
    return "\n".join(formatted)


def read_v1_logs():
    raw = subprocess.check_output(
        ["git", "show", f"{V1_COMMIT}:experiments_mvp/logs/mvp_trials.jsonl"], cwd=ROOT
    ).decode("utf-8")
    records = [json.loads(line) for line in raw.splitlines()]
    return {record["trial"]: record for record in records[1:]}


def acceptance_report(logs, previous, selection):
    pairs = [(dataset, "S1", "M4", baseline, ("mse_norm", "mae_norm"))
             for dataset in ("ETTh1", "Weather") for baseline in ("interp", "M1")]
    outage_cases = (("ETTh1", "S2"), ("Weather", "S2"), ("AQShunyi", "S2"), ("AQShunyi", "S3"))
    pairs += [(dataset, scenario, "full", baseline, ("mse_norm", "outage_mse_norm"))
              for dataset, scenario in outage_cases for baseline in ("interp", "M4", "softmax", "coupled")]

    def get_result(records, dataset, scenario, model):
        return records[f"{dataset}_{scenario}_{model}"]["result"]

    def format_pair(row, keys):
        return " / ".join(metric(row[key]) for key in keys)

    results = []
    for dataset, scenario, model, baseline, keys in pairs:
        old_model = get_result(previous, dataset, scenario, model)
        old_baseline = get_result(previous, dataset, scenario, baseline)
        new_model = get_result(logs, dataset, scenario, model)
        new_baseline = get_result(logs, dataset, scenario, baseline)
        wins = [key for key in keys if new_model[key] < new_baseline[key]]
        better = ("两项均低" if len(wins) == 2 else "仅第一项低" if wins == [keys[0]]
                  else "仅第二项低" if wins else "均未更低")
        results.append(dict(dataset=dataset, scenario=scenario, main=MODELS[model],
                            baseline=MODELS[baseline], old_main=format_pair(old_model, keys),
                            old_baseline=format_pair(old_baseline, keys),
                            main_v2=format_pair(new_model, keys),
                            baseline_v2=format_pair(new_baseline, keys), verdict=better))

    both_s1 = sum(row["verdict"] == "两项均低" for row in results[:4])
    both_outages = sum(row["verdict"] == "两项均低" for row in results[4:])
    header = [
        "## v2 修复前后核心指标对比与客观验收评估",
        "v1 来自仓库提交 `" + V1_COMMIT[:7] + "` 的实验日志。v1 训练上限为 5 轮，v2 为 20 轮且耐心为 5。"
        "S1 尖峰注入概率由 5% 提高到 8%。跨版本变化同时涵盖训练预算、S1 协议和模型实现。"
        "胜负以 v2 同场景的未舍入指标比较。",
        f"M4 在 {both_s1}/4 项 S1 配对中同时降低 MSE 与 MAE。"
        f"完整模型在 {both_outages}/16 项断连配对中同时降低全通道与断连通道 MSE。",
        "### S1 · M4 对比",
        "每个单元格依次列出归一化 MSE / MAE。",
        markdown_table(results[:4], [("dataset", "数据集"), ("baseline", "对照"),
                                     ("old_main", "v1 M4"), ("old_baseline", "v1 对照"),
                                     ("main_v2", "v2 M4"), ("baseline_v2", "v2 对照"),
                                     ("verdict", "v2 验收")]),
        "### S2 与 S3 · 完整模型对比",
        "每个单元格依次列出全通道 MSE / 断连通道 MSE，两项均使用归一化量纲。",
        markdown_table(results[4:], [("dataset", "数据集"), ("scenario", "场景"), ("baseline", "对照"),
                                     ("old_main", "v1 完整模型"), ("old_baseline", "v1 对照"),
                                     ("main_v2", "v2 完整模型"), ("baseline_v2", "v2 对照"),
                                     ("verdict", "v2 验收")]),
        "### 尖峰检出与权重选择",
    ]
    for dataset in ("ETTh1", "Weather"):
        row = get_result(logs, dataset, "S1", "M1")
        header.append(f"- {dataset} 的 {row['visible_injected_spikes']} 个可见注入尖峰中，"
                      f"在同一 v2 受损窗口重算的阈值 5 检出率为 {row['spike_threshold5_recall_pct']:.2f}%，"
                      f"阈值 3 的检出率为 {row['spike_recall_pct']:.2f}%。")
    if selection:
        scores = [dict(weight=f"{trial['weight']:.3f}",
                       etth1=trial["datasets"]["ETTh1"]["validation_mae_norm"],
                       weather=trial["datasets"]["Weather"]["validation_mae_norm"],
                       average=trial["mean_validation_mae_norm"])
                  for trial in selection["candidates"]]
        header += [f"每个候选最多训练 {len(selection['candidates'][0]['datasets']['ETTh1']['epochs'])} 轮。"
                   f"两数据集最佳验证 MAE 的等权均值选出 `{selection['selected_weight']:.3f}`，"
                   "所有对齐组使用此权重。候选阶段只评估训练集和验证集。",
                   markdown_table(scores, [("weight", "权重"), ("etth1", "ETTh1 验证 MAE"),
                                           ("weather", "Weather 验证 MAE"), ("average", "等权均值")])]

    header.append("### 白噪声隶属度与断连曲线")
    coupled_names = ("T (degC)", "Tpot (K)", "Tdew (degC)", "VPmax (mbar)", "VPact (mbar)",
                     "SWDR (W/m�)", "PAR (�mol/m�/s)", "max. PAR (�mol/m�/s)")
    membership_rows = []
    for version, records in (("v1", previous), ("v2", logs)):
        noise_trial = records["Weather_S2_full_noise"]
        maxima = np.asarray(noise_trial["membership"]).max(1)
        maxima_by_channel = dict(zip(noise_trial["channels"], maxima, strict=True))
        coupled = [maxima_by_channel[name] for name in coupled_names]
        membership_rows.append(dict(version=version, noise1=float(maxima[-2]), noise2=float(maxima[-1]),
                                    coupled_min=float(np.min(coupled)), coupled_median=float(np.median(coupled)),
                                    coupled_max=float(np.max(coupled))))
    header += [
        "表中先对测试窗口取平均隶属度，再取每个通道的最大簇值。物理耦合参照包括温度、位温、露点、"
        "最大与实际水汽压，以及短波辐射和两列光合有效辐射（共 8 列）。",
        markdown_table(membership_rows, [("version", "版本"), ("noise1", "Noise_1"),
                                         ("noise2", "Noise_2"), ("coupled_min", "耦合通道最小"),
                                         ("coupled_median", "耦合通道中位数"),
                                         ("coupled_max", "耦合通道最大")]),
    ]
    latest = membership_rows[-1]
    for key, label in (("noise1", "Noise_1"), ("noise2", "Noise_2")):
        value = latest[key]
        relative = ("低于全部 8 个耦合参照通道" if value < latest["coupled_min"]
                    else "低于耦合参照中位数" if value < latest["coupled_median"]
                    else "达到或超过耦合参照中位数")
        change = value - membership_rows[0][key]
        header.append(f"- {label} 的最大平均簇隶属度为 {value:.4f}，{relative}，较 v1 变化 {change:+.4f}。")
    near_zero = sum(latest[key] < .05 for key in ("noise1", "noise2"))
    header.append(f"按图中 0.05 的描述性激活阈值，{near_zero}/2 条白噪声通道的整行测试平均隶属度低于阈值。"
                  "单种子结果仅用于描述本次对照。")
    v1 = previous["Weather_S2_full"]["curve"]
    v2 = logs["Weather_S2_full"]["curve"]
    match_curves(v1, v2)
    curve_rows = []
    actual = np.asarray(v2["target"])
    for version, curve in (("v1 完整模型", v1), ("v2 完整模型", v2)):
        error = np.asarray(curve["forecast"]) - actual
        curve_rows.append(dict(version=version, early=float(error[:24].mean()),
                               horizon=float(error.mean()), first=float(error[0])))
    early_v1 = curve_rows[0]["early"]
    early_v2 = curve_rows[1]["early"]
    verdict = ("降至数值零附近" if abs(early_v2) < .01 else
               "有所减小，仍有均值偏差" if abs(early_v2) < abs(early_v1) else "没有减小")
    header += [
        f"图 3 沿用 Weather 起点 {v2['origin']} 和 `{v2['channel']}`。误差为预测减真值，"
        f"单位为 g/kg。以前 24 步平均有符号误差衡量断连后的初段平移，其绝对值在 v2 {verdict}。"
        "这里将 0.01 g/kg 以内视为数值零附近。"
        f"模型应用的中心修正量为 {v2['delta_center']:+.4f} g/kg。",
        markdown_table(curve_rows, [("version", "版本"), ("first", "首步误差"),
                                    ("early", "前 24 步平均误差"), ("horizon", "全 96 步平均误差")]),
    ]
    return header


def build_report(metadata, rows, trio, complete, logs, previous, selection):
    options = metadata["options"]
    text = ["# 受损传感数据预测 MVP v2 实验结果"]
    if complete:
        text += acceptance_report(logs, previous, selection)
    text += [
        f"本次记录完成 {len(rows)} 组训练及测试，其中包含单独的 Weather 白噪声实验。"
        "所有指标由同目录的逐轮训练记录和滚动测试汇总生成。",
        "## 环境与协议",
        f"- {metadata['gpu']}，显存 {metadata['gpu_capacity_mb']:.0f} MB，驱动 {metadata['driver']}，"
        f"计算能力 {'.'.join(map(str, metadata['compute_capability']))}。"
        f"Python {metadata['python']}，PyTorch {metadata['torch']}，CUDA {metadata['cuda']}，"
        f"NumPy {metadata['numpy']}，pandas {metadata['pandas']}。",
        f"- 固定种子 {metadata['seed']}，历史和预测均为 96 步，4 个专家、Top-2 路由、2 层通道编码器。"
        f"隐藏宽度 {512 if options['official'] else options['width']}，批量 {options['batch_size']}，"
        f"训练窗口采样间隔 {options['train_stride']}，最多训练 {options['epochs']} 轮，"
        f"验证 MAE 选模，早停耐心 5，使用 Adam 和 MAE。"
        "ETTh1 学习率 0.0005，Weather 与 AQShunyi 学习率 0.001。",
        "- 时间切分和测试滚动起点来自 TFB 配置。先取前 80% 作为训练与验证段，再在其中按 "
        "ETTh1/AQShunyi 75%、Weather 87.5% 分割。验证与测试保留每个合格滚动起点，"
        "模型输入和归一化指标共用仅在训练段拟合的逐通道 StandardScaler。",
        "- S1 独立采样 30% 缺失与 8% 正负尖峰，重合位置以缺失为准。尖峰幅度为训练标准差的 4 倍。"
        "S2 对固定随机抽取的约 30% 通道屏蔽最近 48 步，其余通道独立丢弃 10% 观测。"
        "S3 使用真实 NaN，仅在测试阶段对 PM2.5 和 TEMP 加入末尾 24 步断连。",
        "- AQShunyi 保留输入中的真实缺失。所有 AQShunyi 组使用 96 步、全部通道均有真实标签的窗口，"
        "表中记录筛选前后数量，因此顺义结果适用于这批有完整标签的窗口。前向填充只使用最近一次有效观测，"
        "首个观测前使用归一化空间的零值。Weather 保留 TFB 文件的行序，包括一处重复时间戳。",
        "- 预测时间点之前的历史是模型输入的唯一观测来源。MAD 检测用过去 16 步的已观测值，"
        "MAD 阈值为 3。每个预测起点使用窗口内有效点的统一均值和标准差，标准化后按时间顺序前向填充。"
        "修复序列用于路由及原版专家分解，两视图 KL 使用温度 2 和全窗完整度权重。"
        "原版 CCM 使用经筛查和前向填充的历史生成频域掩码。",
        "- 改进 CCM 根据最近 24 步计算写可靠性和读归属，基线漂移取健康同伴的前 48 步与末尾 24 步之差。"
        "跨簇补偿后的表征和软通道亲和掩码送入 DUET 通道 Transformer。亲和度作为注意力先验，零亲和度的非对角连接概率为零。",
        "- Top-2 一致率按窗口和通道计数，比较无噪声路由 logits 的无序专家集合。干净历史仅用于"
        "训练蒸馏及 S1 路由诊断。测试预测独立使用受损输入。显存为 PyTorch 峰值分配，"
        "单位为十进制 MB。每轮耗时覆盖训练批次和设备同步，验证在该计时结束后进行。",
        "## 数据划分",
    ]
    datasets = [next((r for r in rows if r["dataset"] == name and not r["noise"]), None)
                for name in ("ETTh1", "Weather", "AQShunyi")]
    split_fields = [("dataset", "数据集"), ("train_end", "训练结束"), ("validation_end", "验证结束"),
                    ("candidate_train", "训练候选"), ("train_windows", "训练采样"),
                    ("candidate_validation", "验证候选"), ("validation_windows", "验证使用"),
                    ("candidate_test", "测试候选"), ("test_windows", "测试使用")]
    text.append(markdown_table([row for row in datasets if row], split_fields))
    metrics = [("dataset", "数据集"), ("scenario", "场景"), ("method", "模型"), ("mse_norm", "MSE"),
               ("mae_norm", "MAE"), ("outage_mse_norm", "断连通道 MSE"),
               ("agreement_pct", "一致率 %"), ("peak_train_vram_mb", "显存 MB"),
               ("train_epoch_seconds", "秒/轮")]
    labels = ["干净原版 DUET", "受损基线", "TCM 对齐消融", "CCM 对比与消融", "Weather 白噪声诊断"]
    for stage, label in enumerate(labels):
        section = [dict(r, method=MODELS[r["model"]]) for r in rows if r["stage"] == stage]
        if stage == 3:
            section += [dict(r, method=MODELS[r["model"]]) for r in rows
                        if r["stage"] == 1 and r["scenario"] in {"S2", "S3"}]
            section.sort(key=lambda r: (r["dataset"], r["scenario"], r["stage"]))
        if section:
            text += [f"## Stage {stage}｜{label}", markdown_table(section, metrics)]

    results, membership_record, curve = trio
    if complete:
        text.append("## 观察")
        for name in ("ETTh1", "Weather"):
            clean = results[(name, "clean", "zero")]
            s1 = results[(name, "S1", "zero")]
            s2 = results[(name, "S2", "zero")]
            text.append(f"- {name} 补零 DUET 的干净 MSE 为 {clean['mse_norm']:.4f}，"
                        f"S1 为 {s1['mse_norm']:.4f}，S2 为 {s2['mse_norm']:.4f}。")
            baseline = results[(name, "S1", "zero")]
            aligned = results[(name, "S1", "M4")]
            representation = results[(name, "S1", "M2")]
            tcm = results[(name, "S1", "M1")]
            best_alignment = min((results[(name, "S1", m)] for m in ("M1", "M2", "M3", "M4")),
                                 key=lambda r: r["mse_norm"])
            text.append(f"- {name} S1 中，原版、表征对齐和软路由对齐的一致率分别为 "
                        f"{baseline['agreement_pct']:.2f}%、{representation['agreement_pct']:.2f}%、"
                        f"{aligned['agreement_pct']:.2f}%。对应 MSE 分别为 {baseline['mse_norm']:.4f}、"
                        f"{representation['mse_norm']:.4f}、{aligned['mse_norm']:.4f}。M4 相对 M1 的一致率差值为 "
                        f"{aligned['agreement_pct'] - tcm['agreement_pct']:+.2f} 个百分点，MSE 差值为 "
                        f"{aligned['mse_norm'] - tcm['mse_norm']:+.4f}。四组中最低 MSE 来自 "
                        f"{best_alignment['model']}（{best_alignment['mse_norm']:.4f}）。")
        weather_repr = logs["Weather_S1_M2"]
        repr_losses = weather_repr["epochs"]
        text.append(f"- Weather S1 的 M2 表征对齐损失从首轮 {repr_losses[0]['alignment_loss']:.2f} "
                    f"变为末轮 {repr_losses[-1]['alignment_loss']:.2f}，验证 MAE 选择了第 "
                    f"{weather_repr['result']['best_epoch']} 轮。报告保留统一的对齐权重。")
        for name, scenario in (("ETTh1", "S2"), ("Weather", "S2"), ("AQShunyi", "S2"), ("AQShunyi", "S3")):
            group = [r for (d, s, _), r in results.items() if d == name and s == scenario]
            strongest = min(group, key=lambda r: r["mse_norm"])
            full = results[(name, scenario, "full")]
            tcm = results[(name, scenario, "M4")]
            text.append(f"- {name} {scenario} 中 MSE 最低的是 {MODELS[strongest['model']]}（{strongest['mse_norm']:.4f}）。"
                        f"M4 和完整模型的总体 MSE 分别为 {tcm['mse_norm']:.4f}、{full['mse_norm']:.4f}，"
                        f"断连通道 MSE 分别为 {tcm['outage_mse_norm']:.4f}、{full['outage_mse_norm']:.4f}。")
        mem = np.array(membership_record["membership"])
        multi = int(((mem[:-2] >= .05).sum(axis=1) >= 2).sum())
        noise_max = mem[-2:].max(1)
        text.append("- Weather 白噪声诊断沿用未扩展数据的 S2 物理通道断连集合，两条白噪声通道接受 10% 点缺失。")
        text.append(f"- Weather 测试均值中，{multi}/{len(mem)-2} 个真实通道至少对两个簇达到 "
                    f"0.05 隶属度。Noise_1/Noise_2 的最大簇隶属度分别为 "
                    f"{noise_max[0]:.4f}、{noise_max[1]:.4f}。")
        text.append(f"- 断连曲线使用 Weather 首个测试起点 {curve['origin']} 的第一个断连通道 "
                    f"`{curve['channel']}`，选取规则在评估前固定。")
    text += ["## 复现范围",
             "原版模型直接调用仓库中的 DUETModel，新增模型和受损流程由独立驱动运行。"
             f"各场景内的对照共用同一优化配置与数据协议。当前结果来自 {options['epochs']} 轮上限、"
             "单随机种子的可行性验证，"
             "只支持描述本次测量中的差异。Weather/ETTh1 的官方训练宽度可通过 "
             "`--official` 复跑。S3 对应具有真实缺失记录的 AQShunyi。",
             "[运行说明](README.md) · [逐轮日志](logs/mvp_trials.jsonl) · [原始指标表](tables/mvp_metrics.csv)"]
    return "\n\n".join(text) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "runs" / "v2_fixed")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    metadata = json.loads((args.run_dir / "metadata.json").read_text(encoding="utf-8"))
    wanted = {f"{d}_{s}_{m}" for d, ss in (("Weather", ("clean", "S1", "S2")),
                                          ("ETTh1", ("clean", "S1", "S2")),
                                          ("AQShunyi", ("S2", "S3"))) for s in ss
              for m in (("zero",) if s == "clean" else ("zero", "interp", "M1", "M2", "M3", "M4")
                        if s == "S1" else ("zero", "interp", "M4", "softmax", "coupled", "full"))}
    wanted.add("Weather_S2_full_noise")
    if metadata.get("protocol_version") != 2:
        raise SystemExit("Expected v2 run data")
    logs = {key: json.loads((args.run_dir / f"{key}.json").read_text(encoding="utf-8"))
            for key in sorted(wanted) if (args.run_dir / f"{key}.json").exists()}
    previous = read_v1_logs()
    selection_path = args.run_dir / "alignment_selection.json"
    selection = (json.loads(selection_path.read_text(encoding="utf-8"))
                 if selection_path.exists() else None)
    missing = sorted(wanted - logs.keys())
    if missing and not args.allow_partial:
        raise SystemExit(f"Trials pending: {', '.join(missing)}")
    for folder in ("figures", "tables", "logs"):
        (ROOT / folder).mkdir(exist_ok=True)
    rows = sorted((log["result"] for log in logs.values()),
                  key=lambda r: (r["stage"], r["dataset"], r["scenario"], r["model"]))
    write_csv(ROOT / "tables" / "mvp_metrics.csv", rows)
    epochs = [dict(trial=key, **data) for key, log in sorted(logs.items()) for data in log["epochs"]]
    write_csv(ROOT / "tables" / "mvp_epochs.csv", epochs)
    with (ROOT / "logs" / "mvp_trials.jsonl").open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(environment=metadata), ensure_ascii=False) + "\n")
        for key in sorted(logs):
            handle.write(json.dumps(dict(trial=key, **logs[key]), ensure_ascii=False) + "\n")
    if selection:
        (ROOT / "logs" / "v2_alignment_selection.json").write_text(
            json.dumps(selection, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    results = {(r["dataset"], r["scenario"], r["model"]): r for r in rows if not r["noise"]}
    membership_record = logs.get("Weather_S2_full_noise")
    curve = logs.get("Weather_S2_full", {}).get("curve")
    if membership_record:
        plot_membership(membership_record)
    if all((d, "S1", m) in results for d in ("Weather", "ETTh1") for m in ("zero", "M2", "M4")):
        plot_routing(results)
    if curve and "Weather_S2_zero" in logs:
        plot_curve(logs["Weather_S2_zero"], logs["Weather_S2_full"], previous["Weather_S2_full"])
    report = build_report(metadata, rows, (results, membership_record, curve), not missing, logs, previous, selection)
    if missing:
        report += "\n## 待完成\n\n" + "\n".join(f"- {key}" for key in missing) + "\n"
    (ROOT / "MVP_实验结果汇总报告.md").write_text(report, encoding="utf-8")
    print(f"Published {len(rows)} trials, {len(epochs)} epochs, {len(missing)} pending.")


if __name__ == "__main__":
    main()
