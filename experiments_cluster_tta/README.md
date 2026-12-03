# Cluster-Routed Corruption-Immune TTA 独立可行性探测

主结果见 [中文报告](方案一_可行性探测报告.md)。源代码不修改 DUET/v2。

```powershell
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/test_causality.py
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/run_probe.py --epochs 20 --patience 5 --width 512 --train-stride 4 --val-stride 8 --test-stride 4
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/verify_run.py
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/export_report.py
```

依赖：仓库 DUET 所需环境以及 torch、numpy、pandas、scikit-learn、matplotlib。
执行前使用空的 logs/tables 输出目录，保留刚运行的 causality.json；原始 jsonl 使用追加方式，禁止把两次运行误合并。大权重 cache/*.pt 自动被仓库忽略。

`core.py` 为原版骨干包装、因果软裁剪与前填、描述子和簇适配器；`run_probe.py` 为训练和严格前缀流式评测；`test_causality.py` 为运行前硬门禁；`verify_run.py` 为已训练真实数据上的额外变异验证；`export_report.py` 仅从真实日志/CSV 导出报告与图。

C2 使用可自洽的持久流：固定通道每 96 点断连后 48 点，只在尾部断连完整的对齐起点评分，所有方法共用评分起点。AQ 保留真实缺失，评测排除无真实标签的点。完整协议及限时降采样见报告。

`pilot_sgd/` 保留主实验前中止的 128 宽度 SGD 探索；其 CSV 只代表已完成单元，不是主矩阵。pilot 审计中的 backbone_has_grad=true 是训练残留梯度标志，旧版没有清空 grad；后续主实验显式清空梯度并增加权重逐比特冻结断言。主实验使用 Adam，不混用探索结果。
