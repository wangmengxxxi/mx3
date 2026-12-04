# 大论文四大雷区：独立、单次、可审计实验

正式入口：`D:/Miniconda3/envs/pytorch/python.exe -B experiments_thesis_readiness/run_experiment.py`。
运行前必须执行 `test_readiness_gates.py`，得到全部门禁通过记录。入口拒绝任何已存在的 `runs/`，无重评、重训、覆盖或断点恢复开关。正式开始后不得改执行源码。

136 个唯一组合对应四专项的 180 次结果引用。键固定 `(dataset, scenario, H, seed, model)`；A0 与 S3、A4 与 Full 使用统一规范名，绝不以别名重复训练。每个训练／测试阶段以排他 `open('x')` 预占令牌，崩溃后令牌也保留。检查点按验证 MAE 最小值锁定，测试评分包含逐起点平方误差、绝对误差与有效点计数，报表和成对块 Bootstrap 仅读这些充分统计量。

`models.py`、`protocol.py`、`augmentation.py` 由只读 v2 参考派生至本目录；第三方模型只从原仓库导入。所有 Python 调用使用 `-B`，禁止在受保护源码目录生成字节码。本目录之外唯一写入是根 `.gitignore` 末尾的两条缓存规则。

用户已授权的唯一规范补全：Crossformer 构造参数增加 `output_attention=False`，见 `specification_amendment.json`。否则原仓库源码构造时会抛出 AttributeError。原规格所称“9 类”实为 10 类，门禁全部覆盖。

`build_sources.py` 仅为一次性来源可追溯脚本，完成派生后会拒绝再次运行；不要把它当实验入口。`export_report.py` 可在正式结束后独立重导报告，不涉及模型推理。

结果：`大论文前置四大雷区排雷报告.md`。完整训练日志 `runs/epochs.jsonl`，唯一注册表 `runs/registry/`，原始评分 `runs/scores/`，隶属度 `runs/memberships/`，配图 `runs/figures/`，保护目录哈希和数据／执行审计 `runs/audit/`。

实际执行中，Weather 原生数据有一个重复时间戳（全表仍非递减）。初版额外添加的唯一性断言在第 71 组完成后、任何 Weather 训练开始前中断了执行。只删除该额外断言，不改原始数据、不排序、不去重；修复前源码与失败记录永久保存。`continue_unstarted.py` 是针对这次已审计中断的一次性入口：要求恰好 71 组训练及测试完整锁定，只执行剩余 65 个未启动组合，拒绝任何已启动键的重试，并以独占续行令牌防止二次启动。

结束后执行 `analysis/final_audit.py`，再执行 `analysis/final_report.py`，生成最终独立审计与完整中文分析。两者都不加载模型或执行测试推理。
