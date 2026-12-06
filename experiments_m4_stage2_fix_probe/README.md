# M2 热启动与 Stage 2 修复探测

本目录唯一写入位置；所有历史目录仅只读访问。模型与数据源码逐字节复制自 `experiments_option1_confirm`，仅新增独立训练协议。

执行环境为 `D:\Miniconda3\envs\pytorch\python.exe`，始终使用 `-B`，避免向只读历史源码目录写入字节码缓存。

本次正式矩阵共 24 个任务，由 `runs/matrix.json` 固定。训练/测试令牌以排他创建方式预占；训练入口拒绝重启，禁止删除令牌或因测试表现重跑。Weather Dense 首次尝试因新增路由诊断的接口判断错误，在进入 Stage 2 前中断，尚未测试。用户已明确批准该任务唯一一次工程重启；`restart_authorized.py` 将原失败令牌、日志和逐轮记录永久保存在 `runs/audit/failed_attempt_1/`。因此必须披露 24 个唯一任务、25 次训练尝试和 24 次测试。不要再次执行初始化、正式训练、续跑或重启脚本。

代码分工：

- `legacy_runner.py`：原 runner 的逐字节副本，仅用于四个前置 M1/M2 任务和通用工具。
- `run_experiment.py`：仅改变 M4 的热启动和两阶段训练衔接。
- `build_runner.py`：记录该差分如何由原 runner 生成；运行后源码已冻结，不应再执行生成器。
- `gates.py`：未来篡改、跨起点隔离、参数量、M2 热启动与训练/验证冒烟。
- `analysis.py`、`report.py`：仅对锁定评分作统计与中文报告，不实例化预测模型。
- `audit.py`：训练完成后对令牌、哈希、验证选择、阶段恢复和历史文件完整性核验，无训练或预测。

如需重现统计，可以运行 `python -B analysis.py`；这只重算固定账本上的统计，不重新测试模型。完整报告为本目录 `第四章_M2热启动与Stage2修复验证报告.md`。

主检验预注册为 9 项，10,000 次配对时间块 Bootstrap（384 原始步）并统一 Holm 校正；细节见 `runs/preregistered_protocol.json`。未将“p 不显著”作为等效结论。
