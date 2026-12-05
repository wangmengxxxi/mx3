# 阶段 A 独立实验

所有写入限于本目录，父目录的 code、datasets 和四个历史实验目录保持只读。

运行环境：D:\Miniconda3\envs\pytorch\python.exe，Windows PowerShell。

顺序：`python -B gates.py` → `python -B run_experiment.py --smoke` → `python -B run_experiment.py`。
从仓库根运行时添加 `experiments_supplement_stageA/` 路径。
主程序为每个唯一任务启动独立子进程；已启动令牌不可删除或重用。
`python -B report.py` 仅重算锁定评分的统计和报告，不调用模型。

矩阵为58个唯一模型，61个专项引用。顺序A3→A1→A2→A4。
只允许66通道CTF因OOM或600秒无进度而跳过；无总时长硬截止。

已确认修订：低秩对照使用E[N,32]、P[K,32]的无余弦、无Top-m全簇Softmax，保持原K组卷积和全部参数规模；硬聚类使用STE；CTF读取末尾Global Token并逐样本处理缺失。
CTF保留官方模块参数、归一化、注意力连接与Patch丢弃；隔离副本位于vendor/，修改逻辑位于ctf_adapter.py。

统计口径在runs/config.json锁定。J4站点Bootstrap按原始站点身份排除自配对，退化为单一站点的样本拒绝重抽。
物理耦合检验不把通道对当作独立观测，不覆盖随机种子训练方差。
门禁开发中的失败检查保存在smoke/，不是正式训练重试。

核心产物：runs/registry/、runs/scores/、runs/config.json、runs/paired_bootstrap_holm.csv、runs/verdict.json、阶段A_核心公平性与聚类归因裁定报告.md。
