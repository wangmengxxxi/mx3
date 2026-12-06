# 第四章谱聚类初始化探索

仅将原M4的最远点原型初始化替换为谱分组中心初始化，新增17项训练及17条固定第4轮诊断。
原方案为默认，论文题目、总纲、既有报告均保持只读，最终是否采用由用户决定。

在仓库根目录使用 `D:\Miniconda3\envs\pytorch\python.exe -B` 依次运行本目录的 `gates.py`、`run_experiment.py --smoke`、`run_experiment.py` 和 `audit.py`。
旧模型不重训、不重新测试；仅使用原确认实验的纯M1主干、缓存、误差账本和Bootstrap索引。所有写入限定本目录。

核心参数、17单元矩阵和判断规则保存在runs/config.json、runs/matrix.json。
报告及CSV/LaTeX三线表由已锁定逐起点误差生成；不是新的未见集确认实验，不宣称新的谱聚类算法。
关系参数、协同模块参数和整个模型参数分别报告。实例失败保留独占令牌，不静默重试。
