# DUET 受损观测 MVP

在已支持 RTX 5060 的 CUDA 12.8 PyTorch 环境中，从仓库根目录运行。实验机可先执行 `D:\Start-PyTorch.cmd` 激活环境。

```powershell
python -m pip install -r experiments_mvp/requirements.txt
python datasets/download_and_prepare.py
python experiments_mvp/test_protocol.py
python experiments_mvp/run_mvp_suite.py --official --epochs 20 --run-dir experiments_mvp/runs/v2_fixed
python experiments_mvp/export_results.py --run-dir experiments_mvp/runs/v2_fixed
```

上述命令复跑提交的实验矩阵。使用官方 ETTh1、Weather 的骨干宽度 512 和批量 32，逐步枚举训练、验证和测试起点，训练上限统一为 20 轮，验证 MAE 早停耐心为 5。AQShunyi 使用与 Weather 相同的骨干宽度及优化配置。跨视图候选权重 0.020、0.035 和 0.050 在 ETTh1、Weather 的 S1 验证集选择，候选训练上限为 5 轮。单次调试可用 `--trial Weather_S1_M4 --run-dir experiments_mvp/runs/debug`。每组结束后写入 JSON，同一配置重新运行时跳过已完成组。

实验矩阵涵盖干净的 ETTh1、Weather，S1（30% 缺失和 8% 尖峰）的两套受损基线与四组 TCM 消融，S2 的 ETTh1、Weather、AQShunyi 及 S3 的 AQShunyi。S2 和 S3 的六组对照共用各自的滚动起点。额外的 Weather S2 全模型实验追加两条独立高斯噪声通道，沿用原 Weather 实验的物理通道断连集合。AQShunyi 使用具备完整 96 步标签的窗口，实测缺失仍保留在输入历史。因果插补基线使用最近一次有效观测，通道的首次观测前填入归一化空间的零值。

`tables/mvp_metrics.csv` 保存测试指标，`tables/mvp_epochs.csv` 保存逐轮训练和验证指标，`logs/mvp_trials.jsonl` 保存来源记录和配置。图表数据和指标均从完成记录导出。v1 对照取自仓库提交 `4ad5629`。 [MVP 实验结果汇总报告](MVP_实验结果汇总报告.md)
