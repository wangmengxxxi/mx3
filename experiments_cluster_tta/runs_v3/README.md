# V3 缓存权重与验证流选参

入口：`../run_v3_cached_tta.py`；校准模块：`../core_v3.py`。
不训练、删除或覆盖 `../runs_v2/cache/` 的18个基座权重。运行前后SHA256见 logs/run_config.json。

```powershell
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/test_v3_causality.py
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/run_v3_cached_tta.py
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/verify_v3.py
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/export_v3.py
```

已有 run_config.json 时拒绝再次主运行，以免覆盖一次性测试证据。独立重现请在隔离checkout中配置新的输出目录，保留18个本机忽略的权重。

`validation_grid.csv` 为180组真实验证流候选成绩；`selected_hyperparameters.csv` 为18个所选配置；所有验证单元完成后才写 `selection_lock.json` 并进入测试。测试三静态模型与v2原始MSE/MAE字符串严格核对，见 `baseline_identity.jsonl`。

完整36行测试成绩、逐起点误差、激活记录和成对Bootstrap表均位于 tables/。所有选参只用验证流标签评分，在线校准只用受损观测反馈。测试期间校准从零初始化重新开始。

本轮沿用已在验证集早停选过的v2骨干，所以是新增超参的验证流选择与锁定测试，不是独立数据确认。单模块指定512→4映射无法实现95%压缩，真实参数量如报告所列。验证网格中的lr=0是显式静态保护档，不宣称其进行了有效在线适应。
