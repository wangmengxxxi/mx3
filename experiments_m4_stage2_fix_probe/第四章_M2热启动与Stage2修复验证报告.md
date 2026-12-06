# 第四章：M2 热启动与 Stage 2 修复验证报告

建议将此修复包合入第 4 章候选最终训练协议；其主效应、健康通道约束与相对稠密图非劣要求得到本次主检验支持。

必须保留的限制：7/7 个 66 通道 Full 最终均由验证集选择 Stage 1 最佳权重；只有 Weather Full 选择了 Stage 2。因此本次支持的是包含 M2 热启动与验证保底机制的完整修复包，不支持声称 Stage 2 联合微调本身已在 66 通道网络带来预测增益。重构损失稳定并不等于验证误差平稳下降。

24/24 唯一任务完成，其中 4 个第 3 章前置补齐、20 个第 4 章新训；所有已有第 3 章模型仅验证哈希并复用账本。前六站 Full 相对旧 Full 的总体 MSE 变化为 -5.350%，七单元 Full 相对新 Dense 为 -0.171%。以下差值均保留正负号，负值表示误差降低。

## 1. 实验边界与可审计协议

本实验只修改训练衔接，未修改模型源码。models.py、inherited_models.py、data.py、protocol.py、augmentation.py、ctf_adapter.py 与 option1_confirm 的 SHA-256 完全相同；第 3 章补齐调用逐字节复制的 legacy_runner.py 原 train/evaluate_once。M4 初始化公式原样保留，随后按要求覆盖同键 M2 的 base 全部状态与 tau_raw。所有 M4 使用同一学习率、损失、增强、早停和验证选择规则。

Stage 1：4 轮，base 冻结并 eval，Adam(lr=0.002)，loss=rec+0.15·obs_rec+0.05·struct。进入 Stage 2 前恢复验证 MAE 最低的 Stage 1 状态。Stage 2：最多 8 轮，关系参数 E/P/gamma 或 A/gamma 的 lr=5e-5，其他协同参数 lr=2e-4，base lr=1e-4，Adam eps=1e-5；loss=task+penalty.mean()+0.50·rec+0.10·obs_rec+0.05·struct，patience=3。增强概率 0.50、块长 32–96、随机种子规则与原实验一致，梯度裁剪 5。最终在 Epoch 0、Stage 1、Stage 2 全部候选中按最小验证 MAE 锁定，平局取最早轮。

最终共有 24 个唯一完成任务、25 次正式训练尝试和 24 次测试。唯一例外是 Weather Dense：首次在 Stage 1 结束后、Stage 2 和测试之前，被新增路由诊断错误中断（误以为存在 memberships 方法即可用于 Dense，而 Dense 无 E/P）。用户明确批准一次工程重启，诊断条件由检查 memberships 改为检查 E；训练公式、超参数和预注册检验均未改变。失败训练令牌、日志、原始逐轮记录永久保存在 runs/audit/failed_attempt_1/，源码初始与修正后哈希均保留。其余任务均只有一次训练尝试，所有任务均只有一次测试，未因测试表现调参或重跑。该例外必须如实披露，不能称原始“24 次训练尝试”要求完全满足。

固定 Stage 1 最佳检查点与最终检查点在同一次测试会话中诊断评分；若相同则复用预测，不依据诊断或测试指标再选模型。冒烟独立且不调用测试评估。首次冒烟仅覆盖 Stage 1，因此未提前发现上述 Stage 2 诊断接口问题；修正后另做无梯度的三变体接口检查。

| 66 通道结构 | 关系参数 | 协同总参数 |
| --- | --- | --- |
| Dense | 4,422 | 53,132 |
| Hard | 2,530 | 77,112 |
| Full | 2,530 | 77,112 |

42.786% 的节省仅指关系参数，不能推广为协同总参数或总模型参数节省；聚类协同总参数反而较多。前置门禁的未来篡改与跨起点隔离均为逐字节误差 0，并验证 M2 base/tau 热启动一致、Stage 1 base 冻结一致和 Stage 2 恢复哈希一致。

## 2. 修复前后逐轮曲线

以下为 AQBeijing66 × O2 × seed 2021。训练 rec 是该轮随机增强批次上 smooth-L1 重构项的均值，不是同一固定输入上的重构误差；obs_rec 约束的是原实现 collab=raw+ratio·anchor，而非另行新增的 raw 直接监督。旧实验未记录 obs_rec，显示为缺失。

![前六站修复前后逐轮曲线](runs/tables/front_training_curves.png)

| 模型 | 协议 | 轮次 | 阶段 | rec | obs_rec | val_mae |
| --- | --- | --- | --- | --- | --- | --- |
| M4_Dense_Exact | 旧协议 | 4 | Stage1 | 0.111608 | — | 0.558295 |
| M4_Dense_Exact | 旧协议 | 5 | Stage2 | 0.122740 | — | 0.555075 |
| M4_Dense_Exact | 旧协议 | 6 | Stage2 | 0.191790 | — | 0.571677 |
| M4_Dense_Exact | 旧协议 | 7 | Stage2 | 0.279850 | — | 0.599777 |
| M4_Dense_Exact | 新协议 | 4 | Stage1 | 0.111608 | 0.057798 | 0.550177 |
| M4_Dense_Exact | 新协议 | 5 | Stage2 | 0.109845 | 0.057105 | 0.553525 |
| M4_Dense_Exact | 新协议 | 6 | Stage2 | 0.111062 | 0.057246 | 0.556649 |
| M4_Dense_Exact | 新协议 | 7 | Stage2 | 0.112043 | 0.057682 | 0.559286 |
| M4_Cluster_Full | 旧协议 | 4 | Stage1 | 0.110895 | — | 0.557681 |
| M4_Cluster_Full | 旧协议 | 5 | Stage2 | 0.167249 | — | 0.576065 |
| M4_Cluster_Full | 旧协议 | 6 | Stage2 | 0.428257 | — | 0.614587 |
| M4_Cluster_Full | 旧协议 | 7 | Stage2 | 0.473381 | — | 0.599310 |
| M4_Cluster_Full | 新协议 | 4 | Stage1 | 0.110892 | 0.055643 | 0.549681 |
| M4_Cluster_Full | 新协议 | 5 | Stage2 | 0.109792 | 0.055128 | 0.553136 |
| M4_Cluster_Full | 新协议 | 6 | Stage2 | 0.111279 | 0.055583 | 0.557445 |
| M4_Cluster_Full | 新协议 | 7 | Stage2 | 0.113233 | 0.056368 | 0.559917 |

新 Full 最佳 Stage 1 为第 4 轮，最终选择第 4 轮（Stage1）。所有 Stage 2 轮 rec / 恢复候选对应训练轮 rec 的最大比为 1.021；旧协议相对第 4 轮的最大比为 4.269。预注册描述性稳定阈值为 <2，并非显著性检验。

前六站同键 Full 相对 Dense 的总体 MSE 差距：旧协议 +6.139% → 新协议 +0.009%。Full 相对 M2 的健康通道 MSE 变化：旧版 +5.914% → 新版 -0.339%（正号明确表示恶化；目标说明中的负增益需转换为正退化）。

完整逐轮记录：

| 模型 | 协议 | 轮次 | 阶段 | rec | obs_rec | val_mae |
| --- | --- | --- | --- | --- | --- | --- |
| M4_Dense_Exact | 旧协议 | 0 | Epoch0 | 0.000000 | — | 0.572205 |
| M4_Dense_Exact | 旧协议 | 1 | Stage1 | 0.182138 | — | 0.559963 |
| M4_Dense_Exact | 旧协议 | 2 | Stage1 | 0.129202 | — | 0.558821 |
| M4_Dense_Exact | 旧协议 | 3 | Stage1 | 0.117253 | — | 0.558460 |
| M4_Dense_Exact | 旧协议 | 4 | Stage1 | 0.111608 | — | 0.558295 |
| M4_Dense_Exact | 旧协议 | 5 | Stage2 | 0.122740 | — | 0.555075 |
| M4_Dense_Exact | 旧协议 | 6 | Stage2 | 0.191790 | — | 0.571677 |
| M4_Dense_Exact | 旧协议 | 7 | Stage2 | 0.279850 | — | 0.599777 |
| M4_Dense_Exact | 旧协议 | 8 | Stage2 | 0.302169 | — | 0.584211 |
| M4_Dense_Exact | 新协议 | 0 | Epoch0 | 0.000000 | 0.000000 | 0.565476 |
| M4_Dense_Exact | 新协议 | 1 | Stage1 | 0.182138 | 0.104654 | 0.551794 |
| M4_Dense_Exact | 新协议 | 2 | Stage1 | 0.129202 | 0.066491 | 0.550861 |
| M4_Dense_Exact | 新协议 | 3 | Stage1 | 0.117253 | 0.060271 | 0.550565 |
| M4_Dense_Exact | 新协议 | 4 | Stage1 | 0.111608 | 0.057798 | 0.550177 |
| M4_Dense_Exact | 新协议 | 5 | Stage2 | 0.109845 | 0.057105 | 0.553525 |
| M4_Dense_Exact | 新协议 | 6 | Stage2 | 0.111062 | 0.057246 | 0.556649 |
| M4_Dense_Exact | 新协议 | 7 | Stage2 | 0.112043 | 0.057682 | 0.559286 |
| M4_Cluster_Full | 旧协议 | 0 | Epoch0 | 0.000000 | — | 0.572664 |
| M4_Cluster_Full | 旧协议 | 1 | Stage1 | 0.154365 | — | 0.558887 |
| M4_Cluster_Full | 旧协议 | 2 | Stage1 | 0.122416 | — | 0.558413 |
| M4_Cluster_Full | 旧协议 | 3 | Stage1 | 0.115936 | — | 0.557827 |
| M4_Cluster_Full | 旧协议 | 4 | Stage1 | 0.110895 | — | 0.557681 |
| M4_Cluster_Full | 旧协议 | 5 | Stage2 | 0.167249 | — | 0.576065 |
| M4_Cluster_Full | 旧协议 | 6 | Stage2 | 0.428257 | — | 0.614587 |
| M4_Cluster_Full | 旧协议 | 7 | Stage2 | 0.473381 | — | 0.599310 |
| M4_Cluster_Full | 新协议 | 0 | Epoch0 | 0.000000 | 0.000000 | 0.566256 |
| M4_Cluster_Full | 新协议 | 1 | Stage1 | 0.154364 | 0.082740 | 0.551352 |
| M4_Cluster_Full | 新协议 | 2 | Stage1 | 0.122378 | 0.060073 | 0.550354 |
| M4_Cluster_Full | 新协议 | 3 | Stage1 | 0.115795 | 0.057394 | 0.550027 |
| M4_Cluster_Full | 新协议 | 4 | Stage1 | 0.110892 | 0.055643 | 0.549681 |
| M4_Cluster_Full | 新协议 | 5 | Stage2 | 0.109792 | 0.055128 | 0.553136 |
| M4_Cluster_Full | 新协议 | 6 | Stage2 | 0.111279 | 0.055583 | 0.557445 |
| M4_Cluster_Full | 新协议 | 7 | Stage2 | 0.113233 | 0.056368 | 0.559917 |

## 3. 完整指标表：两套 66 通道网络、RealBlock 与 Weather

所有 MSE 按有限标签计分。Mean ± Std 使用种子间样本标准差（ddof=1），只有一个种子时不伪造 Std。旧前六站 Full 的 2022/2023 未运行，Hard 仅运行结构单元 seed 2021；因此每行明确 n，不能将其单种子数值视为三种子均值。

| 数据集 | 场景 | 模型 | n | 种子 | mse | fault_mse | healthy_mse |
| --- | --- | --- | --- | --- | --- | --- | --- |
| AQBeijing66 | O2 | M2_Ch3_SlowBase | 3 | 2021,2022,2023 | 0.715215 ± 0.005370 | 0.780365 ± 0.038622 | 0.693289 ± 0.018892 |
| AQBeijing66 | O2 | old:M4_Cluster_Full | 1 | 2021 | 0.733072（单种子） | 0.761083（单种子） | 0.723644（单种子） |
| AQBeijing66 | O2 | M4_Dense_Exact | 3 | 2021,2022,2023 | 0.691814 ± 0.003234 | 0.692386 ± 0.051951 | 0.691324 ± 0.018463 |
| AQBeijing66 | O2 | M4_Cluster_Hard | 1 | 2021 | 0.698603（单种子） | 0.741280（单种子） | 0.684240（单种子） |
| AQBeijing66 | O2 | M4_Cluster_Full | 3 | 2021,2022,2023 | 0.691383 ± 0.003710 | 0.688591 ± 0.052362 | 0.692013 ± 0.018499 |
| AQBeijing_Heldout66 | O2 | M2_Ch3_SlowBase | 3 | 2021,2022,2023 | 0.769179 ± 0.003909 | 0.867732 ± 0.049562 | 0.736090 ± 0.019055 |
| AQBeijing_Heldout66 | O2 | old:M4_Cluster_Full | 3 | 2021,2022,2023 | 0.749348 ± 0.006829 | 0.782677 ± 0.064541 | 0.737901 ± 0.017400 |
| AQBeijing_Heldout66 | O2 | M4_Dense_Exact | 3 | 2021,2022,2023 | 0.748147 ± 0.001379 | 0.783791 ± 0.058421 | 0.735943 ± 0.019126 |
| AQBeijing_Heldout66 | O2 | M4_Cluster_Hard | 1 | 2021 | 0.751520（单种子） | 0.809734（单种子） | 0.731986（单种子） |
| AQBeijing_Heldout66 | O2 | M4_Cluster_Full | 3 | 2021,2022,2023 | 0.747203 ± 0.003574 | 0.780565 ± 0.063323 | 0.735745 ± 0.017543 |
| AQBeijing_Heldout66 | RealBlock | M2_Ch3_SlowBase | 1 | 2021 | 0.757188（单种子） | 0.953055（单种子） | 0.723394（单种子） |
| AQBeijing_Heldout66 | RealBlock | old:M4_Cluster_Full | 1 | 2021 | 0.730401（单种子） | 0.816092（单种子） | 0.715960（单种子） |
| AQBeijing_Heldout66 | RealBlock | M4_Dense_Exact | 1 | 2021 | 0.735516（单种子） | 0.844955（单种子） | 0.717261（单种子） |
| AQBeijing_Heldout66 | RealBlock | M4_Cluster_Hard | 1 | 2021 | 0.736293（单种子） | 0.845366（单种子） | 0.718451（单种子） |
| AQBeijing_Heldout66 | RealBlock | M4_Cluster_Full | 1 | 2021 | 0.730876（单种子） | 0.817310（单种子） | 0.716167（单种子） |
| Weather | O2 | M2_Ch3_SlowBase | 1 | 2021 | 0.187417（单种子） | 0.262442（单种子） | 0.163665（单种子） |
| Weather | O2 | old:M4_Cluster_Full | 1 | 2021 | 0.182646（单种子） | 0.235672（单种子） | 0.165859（单种子） |
| Weather | O2 | M4_Dense_Exact | 1 | 2021 | 0.174379（单种子） | 0.228712（单种子） | 0.157178（单种子） |
| Weather | O2 | M4_Cluster_Hard | 1 | 2021 | 0.176012（单种子） | 0.233504（单种子） | 0.157811（单种子） |
| Weather | O2 | M4_Cluster_Full | 1 | 2021 | 0.174605（单种子） | 0.230519（单种子） | 0.156903（单种子） |

### 逐单元原始指标与验证选择

| dataset | scenario | seed | model | mse | fault_mse | healthy_mse | best_epoch | selected_stage | best_val_mae |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AQBeijing66 | O2 | 2021 | M2_Ch3_SlowBase | 0.715484 | 0.811298 | 0.683237 | 5 | Stage2 | 0.564293 |
| AQBeijing66 | O2 | 2021 | old:M4_Cluster_Full | 0.733072 | 0.761083 | 0.723644 | 4 | Stage1 | 0.557681 |
| AQBeijing66 | O2 | 2021 | M4_Dense_Exact | 0.693796 | 0.734769 | 0.680006 | 4 | Stage1 | 0.550177 |
| AQBeijing66 | O2 | 2021 | M4_Cluster_Hard | 0.698603 | 0.741280 | 0.684240 | 3 | Stage1 | 0.552453 |
| AQBeijing66 | O2 | 2021 | M4_Cluster_Full | 0.693855 | 0.732292 | 0.680918 | 4 | Stage1 | 0.549681 |
| AQBeijing66 | O2 | 2022 | M2_Ch3_SlowBase | 0.709714 | 0.792719 | 0.681549 | 4 | Stage1 | 0.568537 |
| AQBeijing66 | O2 | 2022 | M4_Dense_Exact | 0.688082 | 0.707959 | 0.681338 | 4 | Stage1 | 0.556653 |
| AQBeijing66 | O2 | 2022 | M4_Cluster_Full | 0.687118 | 0.702927 | 0.681754 | 3 | Stage1 | 0.556714 |
| AQBeijing66 | O2 | 2023 | M2_Ch3_SlowBase | 0.720445 | 0.737078 | 0.715082 | 4 | Stage1 | 0.565282 |
| AQBeijing66 | O2 | 2023 | M4_Dense_Exact | 0.693564 | 0.634429 | 0.712629 | 4 | Stage1 | 0.551821 |
| AQBeijing66 | O2 | 2023 | M4_Cluster_Full | 0.693178 | 0.630554 | 0.713368 | 4 | Stage1 | 0.551674 |
| AQBeijing_Heldout66 | O2 | 2021 | M2_Ch3_SlowBase | 0.764687 | 0.875127 | 0.727627 | 8 | Stage2 | 0.564125 |
| AQBeijing_Heldout66 | O2 | 2021 | old:M4_Cluster_Full | 0.756849 | 0.809353 | 0.739231 | 4 | Stage1 | 0.557607 |
| AQBeijing_Heldout66 | O2 | 2021 | M4_Dense_Exact | 0.749739 | 0.803288 | 0.731770 | 3 | Stage1 | 0.549943 |
| AQBeijing_Heldout66 | O2 | 2021 | M4_Cluster_Hard | 0.751520 | 0.809734 | 0.731986 | 4 | Stage1 | 0.551400 |
| AQBeijing_Heldout66 | O2 | 2021 | M4_Cluster_Full | 0.750566 | 0.803564 | 0.732781 | 4 | Stage1 | 0.549582 |
| AQBeijing_Heldout66 | O2 | 2022 | M2_Ch3_SlowBase | 0.771037 | 0.913181 | 0.722733 | 4 | Stage1 | 0.566633 |
| AQBeijing_Heldout66 | O2 | 2022 | old:M4_Cluster_Full | 0.747705 | 0.829604 | 0.719874 | 3 | Stage1 | 0.555042 |
| AQBeijing_Heldout66 | O2 | 2022 | M4_Dense_Exact | 0.747331 | 0.829969 | 0.719249 | 4 | Stage1 | 0.555316 |
| AQBeijing_Heldout66 | O2 | 2022 | M4_Cluster_Full | 0.747594 | 0.829174 | 0.719872 | 3 | Stage1 | 0.555186 |
| AQBeijing_Heldout66 | O2 | 2023 | M2_Ch3_SlowBase | 0.771812 | 0.814888 | 0.757911 | 4 | Stage1 | 0.564007 |
| AQBeijing_Heldout66 | O2 | 2023 | old:M4_Cluster_Full | 0.743491 | 0.709075 | 0.754598 | 4 | Stage1 | 0.550024 |
| AQBeijing_Heldout66 | O2 | 2023 | M4_Dense_Exact | 0.747370 | 0.718115 | 0.756811 | 4 | Stage1 | 0.550506 |
| AQBeijing_Heldout66 | O2 | 2023 | M4_Cluster_Full | 0.743449 | 0.708956 | 0.754581 | 4 | Stage1 | 0.550013 |
| AQBeijing_Heldout66 | RealBlock | 2021 | M2_Ch3_SlowBase | 0.757188 | 0.953055 | 0.723394 | 5 | Stage2 | 0.543904 |
| AQBeijing_Heldout66 | RealBlock | 2021 | old:M4_Cluster_Full | 0.730401 | 0.816092 | 0.715960 | 5 | Stage2 | 0.544203 |
| AQBeijing_Heldout66 | RealBlock | 2021 | M4_Dense_Exact | 0.735516 | 0.844955 | 0.717261 | 1 | Stage1 | 0.543753 |
| AQBeijing_Heldout66 | RealBlock | 2021 | M4_Cluster_Hard | 0.736293 | 0.845366 | 0.718451 | 1 | Stage1 | 0.543754 |
| AQBeijing_Heldout66 | RealBlock | 2021 | M4_Cluster_Full | 0.730876 | 0.817310 | 0.716167 | 2 | Stage1 | 0.543663 |
| Weather | O2 | 2021 | M2_Ch3_SlowBase | 0.187417 | 0.262442 | 0.163665 | 11 | Stage2 | 0.326539 |
| Weather | O2 | 2021 | old:M4_Cluster_Full | 0.182646 | 0.235672 | 0.165859 | 1 | Stage1 | 0.311827 |
| Weather | O2 | 2021 | M4_Dense_Exact | 0.174379 | 0.228712 | 0.157178 | 6 | Stage2 | 0.303070 |
| Weather | O2 | 2021 | M4_Cluster_Hard | 0.176012 | 0.233504 | 0.157811 | 5 | Stage2 | 0.303776 |
| Weather | O2 | 2021 | M4_Cluster_Full | 0.174605 | 0.230519 | 0.156903 | 5 | Stage2 | 0.304225 |

### 固定 Stage 1 与最终候选的诊断对比

| dataset | scenario | seed | model | stage1_best_epoch | selected_epoch | selected_stage | stage1_mse | selected_mse | stage1_fault_mse | selected_fault_mse | stage1_healthy_mse | selected_healthy_mse |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AQBeijing66 | O2 | 2021 | M4_Dense_Exact | 4 | 4 | Stage1 | 0.693796 | 0.693796 | 0.734769 | 0.734769 | 0.680006 | 0.680006 |
| AQBeijing66 | O2 | 2021 | M4_Cluster_Hard | 3 | 3 | Stage1 | 0.698603 | 0.698603 | 0.741280 | 0.741280 | 0.684240 | 0.684240 |
| AQBeijing66 | O2 | 2021 | M4_Cluster_Full | 4 | 4 | Stage1 | 0.693855 | 0.693855 | 0.732292 | 0.732292 | 0.680918 | 0.680918 |
| AQBeijing66 | O2 | 2022 | M4_Dense_Exact | 4 | 4 | Stage1 | 0.688082 | 0.688082 | 0.707959 | 0.707959 | 0.681338 | 0.681338 |
| AQBeijing66 | O2 | 2022 | M4_Cluster_Full | 3 | 3 | Stage1 | 0.687118 | 0.687118 | 0.702927 | 0.702927 | 0.681754 | 0.681754 |
| AQBeijing66 | O2 | 2023 | M4_Dense_Exact | 4 | 4 | Stage1 | 0.693564 | 0.693564 | 0.634429 | 0.634429 | 0.712629 | 0.712629 |
| AQBeijing66 | O2 | 2023 | M4_Cluster_Full | 4 | 4 | Stage1 | 0.693178 | 0.693178 | 0.630554 | 0.630554 | 0.713368 | 0.713368 |
| AQBeijing_Heldout66 | O2 | 2021 | M4_Dense_Exact | 3 | 3 | Stage1 | 0.749739 | 0.749739 | 0.803288 | 0.803288 | 0.731770 | 0.731770 |
| AQBeijing_Heldout66 | O2 | 2021 | M4_Cluster_Hard | 4 | 4 | Stage1 | 0.751520 | 0.751520 | 0.809734 | 0.809734 | 0.731986 | 0.731986 |
| AQBeijing_Heldout66 | O2 | 2021 | M4_Cluster_Full | 4 | 4 | Stage1 | 0.750566 | 0.750566 | 0.803564 | 0.803564 | 0.732781 | 0.732781 |
| AQBeijing_Heldout66 | O2 | 2022 | M4_Dense_Exact | 4 | 4 | Stage1 | 0.747331 | 0.747331 | 0.829969 | 0.829969 | 0.719249 | 0.719249 |
| AQBeijing_Heldout66 | O2 | 2022 | M4_Cluster_Full | 3 | 3 | Stage1 | 0.747594 | 0.747594 | 0.829174 | 0.829174 | 0.719872 | 0.719872 |
| AQBeijing_Heldout66 | O2 | 2023 | M4_Dense_Exact | 4 | 4 | Stage1 | 0.747370 | 0.747370 | 0.718115 | 0.718115 | 0.756811 | 0.756811 |
| AQBeijing_Heldout66 | O2 | 2023 | M4_Cluster_Full | 4 | 4 | Stage1 | 0.743449 | 0.743449 | 0.708956 | 0.708956 | 0.754581 | 0.754581 |
| AQBeijing_Heldout66 | RealBlock | 2021 | M4_Dense_Exact | 1 | 1 | Stage1 | 0.735516 | 0.735516 | 0.844955 | 0.844955 | 0.717261 | 0.717261 |
| AQBeijing_Heldout66 | RealBlock | 2021 | M4_Cluster_Hard | 1 | 1 | Stage1 | 0.736293 | 0.736293 | 0.845366 | 0.845366 | 0.718451 | 0.718451 |
| AQBeijing_Heldout66 | RealBlock | 2021 | M4_Cluster_Full | 2 | 2 | Stage1 | 0.730876 | 0.730876 | 0.817310 | 0.817310 | 0.716167 | 0.716167 |
| Weather | O2 | 2021 | M4_Dense_Exact | 4 | 6 | Stage2 | 0.177301 | 0.174379 | 0.230790 | 0.228712 | 0.160367 | 0.157178 |
| Weather | O2 | 2021 | M4_Cluster_Hard | 3 | 5 | Stage2 | 0.178497 | 0.176012 | 0.235315 | 0.233504 | 0.160508 | 0.157811 |
| Weather | O2 | 2021 | M4_Cluster_Full | 1 | 5 | Stage2 | 0.177509 | 0.174605 | 0.233204 | 0.230519 | 0.159877 | 0.156903 |

阶段诊断只用于解释变化。没有以测试结果回退检查点，也没有把旧固定 epoch4 与新验证最佳 Stage 1 当作相同选择规则。

## 4. 配对块 Bootstrap 与 F1–F5 预注册裁定

固定 10,000 次 circular moving-block Bootstrap，块长 384 个原始时间步（测试 stride=8，对应连续 48 个预测起点）。每个 dataset/scenario 内跨模型、跨种子共享起点抽样，各 dataset/scenario 独立抽样；汇总时单元等权。按分子/有效计数重算 MSE，保留缺失标签与故障分母，未对重叠预测点做独立抽样。跨种子共享时间抽样防止把同一时段当成独立时间样本，但 CI 仍是对这些固定种子和固定站点的条件时间不确定性，不能代表任意新种子或新站点泛化。

差值定义为新 Full − 基线；相对差值为 new/base−1，先在每单元计算再等权平均。95% CI 为未校正的双侧百分位区间；所有 9 个预注册主检验统一 Holm 校正，p 使用带 +1 的 bootstrap 符号尾概率。优效和非劣为单侧（H0: 相对变化≥阈值），F2 fault/healthy 为相对零差的双侧检验。非劣阈值 F1=1.5%、F2=1.0%、F4=0.5%；只有均值落入容差不能称为统计非劣。F3/F4 的“全部单元”预定义为七个 66 通道单元加 Weather，共 8 个；F5 为四个结构单元。

| 判据 | 裁定 | 证据 |
| --- | --- | --- |
| F1：前六站衔接修复 | 通过 | Stage2/Stage1 rec 最大比 1.021（旧 4.269）；对旧版 MSE -5.350%；对 Dense +0.009%；须同时满足显著改善与 1.5% 非劣 |
| F2：七单元相对 Dense | 总体 MSE 非劣通过 | MSE -0.171%；fault -0.895%；healthy +0.011%；关系参数节省 42.786% |
| F3：八单元相对 M2 主效应 | 通过 | fault -11.538%；MSE -3.608%；两个终点均须 Holm p<0.05 |
| F4：八单元健康通道 | 0.5% 非劣通过 | healthy -0.726%；95% CI [-1.190%, -0.342%] |
| F5：四结构单元软 vs 硬 | 通过 | fault -1.643%；平均活跃簇差 +1.750；coupling_margin 见结构表，未预设其显著性门槛 |

| 检验 | 单元 | 指标 | 相对变化 | 相对95CI | 绝对差 | 绝对95CI | p | Holm_p | 阈值 | 检验通过 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F1_old_mse | 1 | mse | -5.350% | [-6.838%, -3.486%] | -0.039217 | [-0.061559, -0.021094] | 0.000100 | 0.000900 | +0.000% | True |
| F1_dense_mse_NI | 1 | mse | +0.009% | [-0.208%, +0.219%] | 0.000059 | [-0.001276, +0.001560] | 0.000100 | 0.000900 | +1.500% | True |
| F2_mse_NI | 7 | mse | -0.171% | [-0.299%, -0.066%] | -0.001252 | [-0.002133, -0.000435] | 0.000100 | 0.000900 | +1.000% | True |
| F2_fault_mse | 7 | fault_mse | -0.895% | [-1.471%, -0.482%] | -0.006958 | [-0.010813, -0.003766] | 0.000200 | 0.000900 | +0.000% | True |
| F2_healthy_mse | 7 | healthy_mse | +0.011% | [-0.077%, +0.089%] | 0.000054 | [-0.000555, +0.000712] | 0.843516 | 0.843516 | +0.000% | False |
| F3_fault_mse | 8 | fault_mse | -11.538% | [-13.960%, -9.563%] | -0.088062 | [-0.107512, -0.072013] | 0.000100 | 0.000900 | +0.000% | True |
| F3_mse | 8 | mse | -3.608% | [-4.489%, -2.936%] | -0.022068 | [-0.026301, -0.018382] | 0.000100 | 0.000900 | +0.000% | True |
| F4_healthy_NI | 8 | healthy_mse | -0.726% | [-1.190%, -0.342%] | -0.002357 | [-0.004682, +0.000437] | 0.000100 | 0.000900 | +0.500% | True |
| F5_fault | 4 | fault_mse | -1.643% | [-2.618%, -0.884%] | -0.011550 | [-0.017258, -0.006891] | 0.000100 | 0.000900 | +0.000% | True |

F2 的 fault/healthy 双侧“通过”仅表示检出非零差异，方向必须结合正负号解释，不自动代表 Full 占优。主检验以外的逐单元比较仅作描述，详见 descriptive_pairs.csv；未加入主检验族或用来替换失败的预注册终点。

## 5. 软重叠与硬聚类结构诊断

| dataset | scenario | model | active_clusters | dead_clusters | total_clusters | coupling_margin |
| --- | --- | --- | --- | --- | --- | --- |
| Weather | O2 | M4_Cluster_Hard | 5 | 2 | 7 | — |
| Weather | O2 | M4_Cluster_Full | 7 | 0 | 7 | — |
| AQBeijing66 | O2 | M4_Cluster_Hard | 8 | 3 | 11 | 0.438823 |
| AQBeijing66 | O2 | M4_Cluster_Full | 10 | 1 | 11 | 0.396380 |
| AQBeijing_Heldout66 | O2 | M4_Cluster_Hard | 9 | 2 | 11 | 0.400322 |
| AQBeijing_Heldout66 | O2 | M4_Cluster_Full | 11 | 0 | 11 | 0.340326 |
| AQBeijing_Heldout66 | RealBlock | M4_Cluster_Hard | 10 | 1 | 11 | 0.321309 |
| AQBeijing_Heldout66 | RealBlock | M4_Cluster_Full | 11 | 0 | 11 | 0.419129 |

活跃簇定义为成员权重列和严格大于 0；死簇为零列。coupling_margin=跨站同要素平均 (U Uᵀ) − 跨站不同要素平均 (U Uᵀ)，排除同站通道对，使用包含 gamma 门控的原始隶属度。Weather 没有站点×要素对应关系，记为不适用；不人为构造映射。Full 的 coupling_margin 在两个 O2 结构单元低于 Hard，在 RealBlock 高于 Hard，因此不支持“所有结构指标均占优”。该结构指标为描述性证据，不由预测误差优势自动推出。

### 极小关系学习率下的实际路由变化

| 任务 | 最大路由支持变化比例 |
| --- | --- |
| AQBeijing66__O2__H96__seed2021__M4_Cluster_Full | 0.008264 |
| AQBeijing66__O2__H96__seed2021__M4_Cluster_Hard | 0.068871 |
| AQBeijing66__O2__H96__seed2022__M4_Cluster_Full | 0.013774 |
| AQBeijing66__O2__H96__seed2023__M4_Cluster_Full | 0.005510 |
| AQBeijing_Heldout66__O2__H96__seed2021__M4_Cluster_Full | 0.000000 |
| AQBeijing_Heldout66__O2__H96__seed2021__M4_Cluster_Hard | 0.093664 |
| AQBeijing_Heldout66__O2__H96__seed2022__M4_Cluster_Full | 0.008264 |
| AQBeijing_Heldout66__O2__H96__seed2023__M4_Cluster_Full | 0.011019 |
| AQBeijing_Heldout66__RealBlock__H96__seed2021__M4_Cluster_Full | 0.022039 |
| AQBeijing_Heldout66__RealBlock__H96__seed2021__M4_Cluster_Hard | 0.016529 |
| Weather__O2__H96__seed2021__M4_Cluster_Full | 0.000000 |
| Weather__O2__H96__seed2021__M4_Cluster_Hard | 0.054422 |

比例指相对恢复的 Stage 1 最佳状态，N×K 隶属度支持矩阵发生改变的条目占比。lr=5e-5 是小步微调，不是冻结关系参数；若该比例非零，就不能声称“锁死”离散 top-k。并且本实验没有单独操纵锚点或各个修复因素，不能据整体改善认定某一因素是唯一根因。

## 6. 数据语义、限制与最终建议

必须保留的限制：7/7 个 66 通道 Full 最终均由验证集选择 Stage 1 最佳权重；只有 Weather Full 选择了 Stage 2。因此本次支持的是包含 M2 热启动与验证保底机制的完整修复包，不支持声称 Stage 2 联合微调本身已在 66 通道网络带来预测增益。重构损失稳定并不等于验证误差平稳下降。

RealBlock 完全沿用 option1_confirm 的定义：源数据保留原生 NaN，同时仅在测试区间追加可核验的人工块遮挡；fault 指标要求整段未来有限标签。真正原生缺失处没有真值，因此本实验不能直接报告原生 NaN 的重构准确率，也不能把该场景描述成纯原生缺失的有真值评测。

验证评分仍沿用原实验的批量 forward；测试评分沿用逐起点 predict_causal，因此两者数值不能混同。没有增加训练预算以追求测试优势；唯一经用户批准的工程重启已在第 1 节披露。没有重训或重测已锁定旧模型，缺失历史任务在表中如实保留。该实验联合更改热启动、Stage 1 恢复、学习率/Adam eps 与损失权重，只能评价修复包整体，不能分离每项修正的因果贡献。

建议将此修复包合入第 4 章候选最终训练协议；其主效应、健康通道约束与相对稠密图非劣要求得到本次主检验支持。

## 7. 文件与完整性审计

历史保护清单 5267 个文件，开跑前后 SHA-256 全量比较 unchanged=True；changed/added/removed=0/0/0。训练阶段耗时 40.00 分钟（含各任务进程启动、数据准备、测试和最终哈希核验）。

- protected_before.json / protected_after.json：历史文件全量清单。
- gate_results.json：门禁、热启动验证与 1-epoch 冒烟。
- runs/preregistered_protocol.json / config.json / matrix.json：预注册协议和 24 任务矩阵。
- runs/audit/source_lock.json：冻结训练源码哈希；legacy_runner.py 为未改动的旧 runner。
- runs/registry/：24 对独占训练/测试令牌；runs/cache/：最终与阶段诊断检查点。
- runs/epochs.jsonl：逐轮损失、验证误差、学习率与路由诊断。
- runs/primary9.json：Holm 主检验；runs/audit/*bootstrap_indices.npz：可复现抽样索引。
- runs/tables/：完整指标、Mean±Std、阶段诊断、逐单元差值与结构表。
- runs/audit/analysis_inputs.json：本次统计读取的检查点、评分及索引哈希。
