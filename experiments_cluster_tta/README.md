# Cluster-Routed Corruption-Immune TTA 独立可行性探测

首轮结果见 [首轮报告](方案一_可行性探测报告.md)，精修结果见 [v2报告](方案一_v2精修验证报告.md)。源代码不修改 DUET 主仓实现和 experiments_mvp。首轮原始产出原样保留；五个首轮脚本归档于 source_v1，首轮 Git 提交为 `54dc6ca`。

```powershell
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/test_causality.py
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/run_probe.py --epochs 20 --patience 5 --width 512 --train-stride 2 --val-stride 2 --test-stride 2
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/verify_run.py
& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/export_v2.py
```

依赖：仓库 DUET 所需环境以及 torch、numpy、pandas、scikit-learn、matplotlib。
默认新产出为 runs_v2；执行前使用空的 logs/tables 输出目录，保留刚运行的 causality.json；原始 jsonl 使用追加方式，已有 epochs.jsonl 会拒绝覆盖，禁止把两次运行误合并。大权重 cache/*.pt 自动被仓库忽略。--output-dir 可另选新目录，需复制刚通过的门禁 JSON；verify_run/export_v2 当前面向 runs_v2。

`core.py` 为原版骨干包装、双判据因果突跳软裁剪与前填、top-2/0.07 路由和8完整+2部分反馈、两步Adam；`run_probe.py` 为训练和严格前缀流式评测；`test_causality.py` 为运行前门禁；`verify_run.py` 为已训练真实数据额外变异验证；`export_v2.py` 仅从真实日志/CSV 导出v2报告与图。原 export_report.py 仅供首轮归档查阅，不要用它生成v2报告。

v2 C2 为全通道独立半马尔可夫随机块断连流，24..72步中断，长期期望20%块缺失，叠加5%零星丢包和2%尖峰；C1仍为30%丢包+8%尖峰。全部测试推进起点评分，三种数据切分统一起点步长2，每16个原始时刻校准。AQ保留真实NaN，评分逐点排除无真实标签。初次额外缺失正弦压力测试的失败保留于 runs_v2/logs，不能声称所有真实峰值零误伤。

`pilot_sgd/` 保留主实验前中止的 128 宽度 SGD 探索；其 CSV 只代表已完成单元，不是主矩阵。pilot 审计中的 backbone_has_grad=true 是训练残留梯度标志，旧版没有清空 grad；后续主实验显式清空梯度并增加权重逐比特冻结断言。主实验使用 Adam，不混用探索结果。
