# v2 锁定裁定实验

本目录为独立修正实现，历史 v1 源码与 runs_v1 均只读。
在仓库根目录使用 CUDA PyTorch 环境执行 `python -B experiments_channel_cluster_s4/v2/run_experiment.py`。
主程序在创建全新 runs_v2 后自动执行 CPU/CUDA 前置门禁、12 单元训练与唯一测试遍历、报告导出及最终审计。
输出目录已存在时一律拒绝运行；无恢复、重评或覆盖开关。
单独复核门禁使用 `python -B experiments_channel_cluster_s4/test_s4_causality_v2.py`，不会读取测试集或写入 runs_v2。
报告导出仅读取已保存的评分、训练相关矩阵、固定案例和审计记录，不运行模型。

本轮已执行完毕：12/12 严格单次测试通过，但 Dense 实际多加了发送端门控，
与指定单端门控公式有偏差。因此不能称原定严格算法规范已完整满足。
具体见 `runs_v2/audit/specification_deviation.json` 与最终报告。
重导报告使用上一级 `export_report_v2.py`，以保留该偏差及接近零的负CI下界披露。
冻结的 v2 Python 执行源码、权重与原始评分均保留未改。
