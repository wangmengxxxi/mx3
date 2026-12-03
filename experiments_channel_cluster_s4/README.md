# 新第4章独立实测

此目录不导入旧实验，不修改 `code/DUET/`；通过外部封装保留原DUET骨干。
权重保存在被忽略的 `runs_v1/cache/`，历史目录及缓存均保留。

固定实验为4数据集×3持久损坏流×5模型。切分、训练配置、运行前裁定门槛见
`runs_v1/config.json`；每轮记录导出为 `training_log_full.json`，唯一验证选择见 `selection.csv`。
`audit/*test_ledger.json` 分开记录有效与作废评分次数。本轮发现原DUET稀疏
派发的批内浮点依赖后，六单元批量评分作废并保留于
`audit/invalidated_batch_scores/`；修正为逐窗口隔离推理后复用原权重评分。
因此本轮不能声称字面上满足“仅测试一次”，最终报告将此作为独立未通过项。

在仓库根目录、具备CUDA版PyTorch/NumPy/pandas/matplotlib的环境运行：

```powershell
python experiments_channel_cluster_s4/test_s4_causality.py
python experiments_channel_cluster_s4/run_experiment.py
python experiments_channel_cluster_s4/export_report.py
```

本轮一次性因果纠错记录见 `audit/protocol_correction.json`；恢复命令为
`run_experiment.py --resume-causal-audit`，只允许复用已锁定选择，已有有效评分
账本会拒绝再次评估。不要对已完成运行再次执行该命令。

已锁定的 `runs_v1/config.json` 会阻止主实验被误重跑。复核现有结果只需运行
`export_report.py`，它不加载模型或测试输入。新的独立复现实验应使用新的输出目录，
不得删除现有账本后对同一测试集调参重评。

- `protocol.py`：仅训练段标准化/相关性、持久半马尔可夫故障、因果整流预处理。
- `channel_cluster_collab.py`：稀疏重叠通道分簇、严格留一协同、Dense对照、DUET封装。
- `test_s4_causality.py`：CPU/CUDA字节级未来篡改、留一法及前填/遮挡边界门禁。
- `run_experiment.py`：离线训练、验证早停、唯一测试评分、受保护目录哈希核验。
- `export_report.py`：成对时间块Bootstrap、专项统计、固定案例及完整中文裁定。

测试MSE/MAE均为训练统计量标准化后的点加权值，原生NaN标签不评分。
所有模型共享起点与故障流；`scores/` 保存逐起点误差和有效点数，支持复核置信区间。
热图固定O2场景，案例固定每数据集测试时间顺序上的首个全窗黑屏通道，不按收益选图。
