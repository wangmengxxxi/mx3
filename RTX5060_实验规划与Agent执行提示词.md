# RTX 5060 远程实验规划方案与 Agent 自动化执行提示词

- **目标仓库**：`git@github.com:wangmengxxxi/mx3.git`
- **协同工作流**：主力规划端（当前机器）制定方案并推送 $\rightarrow$ 算力实验端（**RTX 5060 8G**）拉取仓库、由 Agent 自动完成环境适配、代码实现、MVP 四阶段实验与出图 $\rightarrow$ 结果与代码 commit & push 回传 `mx3.git` $\rightarrow$ 当前机器 `git pull` 审阅定稿开题。
- **制定日期**：2026 年 12 月 3 日

---

## 一、 双机 Git 协同操作闭环（你的手动步骤，共 3 步）

### Step 1：在当前电脑把本文件一并推上仓库
在当前项目的终端里执行：
```powershell
git add .
git commit -m "docs: 新增 RTX 5060 MVP 实验执行规划与 Agent 自动化提示词"
git push origin main
```

### Step 2：在你的 RTX 5060 电脑上拉取仓库
在 5060 电脑的终端里找一个干净英文或中文目录执行：
```powershell
git clone git@github.com:wangmengxxxi/mx3.git
cd mx3
```
用 Antigravity（或 Cursor / Claude Code / Codex）打开这个 `mx3` 文件夹，直接把本文档 **第三节的【Agent 终极执行提示词】** 整段复制发给它即可全自动开跑！

### Step 3：5060 跑完回传后，在当前电脑拉取成果
等 5060 端 Agent 完成 `git push` 后，回到当前电脑执行：
```powershell
git pull origin main
```
直接查看自动回传的 `experiments_mvp/MVP_实验结果汇总报告.md`、`tables/` 和 `figures/` 即可！

---

## 二、 RTX 5060 最小可行性验证（MVP）四阶段实验规划

为确保在 **2～4 小时内** 稳妥拿到足以支撑开题报告与大论文框架的硬核数据（避免一上来盲目跑 25 个数据集卡死数天），实验严格按以下 **4 个递进阶段** 执行：

| 阶段 | 实验目标 | 选定数据集与步长 | 核心产出指标与判据 |
| :--- | :--- | :--- | :--- |
| **Stage 0**<br>环境与干净基线核验 | 适配 RTX 5060 (Blackwell `sm_120`, CUDA 12.8 + PyTorch 2.7+)，复现原版干净 `DUET` | `ETTh1.csv`、`Weather.csv`<br>(`seq_len=96, horizon=96`) | 记录干净数据下原版 `DUET` 的 MSE / MAE、峰值显存（预计 <3GB）与单轮耗时，确认评测管线零误差。 |
| **Stage 1**<br>受损注入与退化下界 | 建立无数据泄漏的标准受损注入器，测出原版模型退化幅度 | `ETTh1`、`Weather`、`AQShunyi`<br>(`seq_len=96, horizon=96`) | 测出 **S1（30%随机缺失 + 5%尖峰）** 与 **S2（30%通道末尾连续断连48步 + 10%缺失）** 下 `DUET(补零)` 与 `线性插值+DUET` 的恶化幅度（预计恶化 15%–45%）。 |
| **Stage 2**<br>第 3 章（改进 TCM）闭环与对齐消融 | 实现因果 MAD 尖峰屏蔽 + 掩码 `RevIN`/分解 + 加噪前稠密软路由 KL 自蒸馏 | `ETTh1`、`Weather`<br>重点测试 **场景 S1** | 1. 相比原版显著降低 S1 下的 MSE/MAE；<br>2. **四组同骨干消融**：`无对齐` vs `隐表征对齐(Merlin式)` vs `输出对齐` vs `软路由概率对齐`；<br>3. 统计完整-受损视图 Top-$K$ 专家路由一致率提升。 |
| **Stage 3**<br>第 4 章（改进 CCM）闭环与可解释出图 | 实现读写角色解耦画像 + 可能性/非穷尽重叠门控 + 正交约束 + 写可靠性净化跨簇恢复 | `Weather`、`ETTh1`、`AQShunyi`（含真实缺失验证）<br>重点测试 **场景 S2** | 1. 在 S2（长时连续断连）下显著优于 `仅含第3章模型` 与 `Softmax 通道聚类(NeurIPS'24 CCM式)`；<br>2. 导出 **3 张高分辨率可解释性论文配图**（含拼入纯随机噪声假通道被自动全零排斥的重叠隶属热力图）。 |

---

## 三、 直接发给 RTX 5060 端 AI 的【终极执行提示词（Prompt）】

> **使用方法**：在 RTX 5060 电脑上打开克隆下来的 `mx3` 仓库后，新建 Agent 对话，将下方代码块内的全部内容**原封不动复制粘贴**发送给它：

```markdown
你现在运行在我的算力实验机（NVIDIA RTX 5060 8GB 显存，Blackwell 架构）上。当前工作区是从 `git@github.com:wangmengxxxi/mx3.git` 拉取的硕士毕设主项目仓库。

请先完整阅读根目录下的两份核心设计文档：
1. `鲁棒重叠双聚类时序预测_新选题方案.md`
2. `国内外文献查新与近邻对比报告.md`

你的核心任务是：**在不破坏原版 DUET 基线可复现性的前提下，完成环境适配、编写高内聚模块化的改进模型代码、按四阶段跑通最小可行性验证（MVP）全套对比与消融实验、生成论文级可视化图表与真实数据报告，并将全部代码与实验成果安全提交推送到远程仓库 `origin/main`。**

请严格遵守以下工程规范与分步执行要求：

### 一、 铁律与红线（最高优先级）
1. **严禁伪造或硬编码任何实验数字**：所有 MSE、MAE、路由一致率、显存与耗时数据必须 100% 来自真实训练与测试日志！如果某个超参或子模块初次运行未涨点，允许你在验证集上合理排查 Bug、调整损失权重或门控温度，并在报告中如实记录调参前后对比；即便某项消融收益微弱也必须如实报告，绝不允许编造数据。
2. **严禁未来信息泄漏（Zero Data Leakage）**：
   - 受损观测注入（随机点缺失、尖峰脉冲、尾部连续块状断连）仅作用于输入历史窗口 `x`（长度为 `seq_len=96`），预测目标 `y`（长度为 `horizon=96`）保持真实完整用于评测；
   - 尖峰检测（滑动中位数与 MAD）、掩码统计归一化（Mask-Aware RevIN）、跨簇补偿均只能使用历史窗口 `t <= 当前时刻` 的因果有效观测信息，严禁偷看未来真值或测试集全局统计量。
3. **非侵入式代码组织**：
   - 保持原版 `code/DUET/ts_benchmark/baselines/duet/models/duet_model.py` 原有行为完全可用（以便公平跑原版基线）；
   - 在 `code/DUET/ts_benchmark/baselines/duet/` 下新建清晰的模块化文件（如 `robust_overlapping_duet.py` 及对应 layers 模块，并在适配器中注册新模型名如 `duet.RobustOverlappingDUET` 或编写基于相同数据切分协议的统一评测驱动脚本 `experiments_mvp/run_mvp_suite.py`），确保训练/验证/测试划分（严格对齐 TFB `rolling_forecast_config.json`）、随机种子（固定 `seed=2021`）与归一化口径和原版 DUET 100% 公平一致！
4. **Git 大文件防爆红线**：
   - 检查并更新根目录 `.gitignore`，强制忽略所有模型权重与大体积中间文件（`*.pt`, `*.pth`, `*.ckpt`, `*.bin`, `code/DUET/result/`, `datasets/raw_csv/*.zip`, `__pycache__/`），确保没有任何单个待提交文件超过 45MB。

---

### 二、 分阶段执行清单

#### 阶段 0：硬件环境与数据集就绪核验
1. 检查当前机器 Python 与 Conda 环境及 `nvidia-smi`：
   - 注意 RTX 5060 为 Blackwell (`sm_120`) 架构，需确保 PyTorch 支持 CUDA 12.8（如 PyTorch 2.7+ `cu128`），验证 `torch.cuda.is_available() == True` 且能在 GPU 上正常执行矩阵乘法与 `torch.fft.rfft`。若现有环境缺失依赖，请新建或补齐依赖（`numpy`, `pandas`, `scikit-learn`, `scipy`, `einops`, `reformer_pytorch`, `matplotlib`, `seaborn`, `tqdm`, `statsmodels`, `lightgbm`）。
2. 检查 `code/DUET/dataset/forecasting/FORECAST_META.csv` 及 `Weather.csv`、`ETTh1.csv`、`AQShunyi.csv` 是否在位；若因 `.gitignore` 缺失，直接运行 `python datasets/download_and_prepare.py` 自动下载生成。
3. 在干净无损的 `ETTh1.csv` 与 `Weather.csv`（固定 `seq_len=96, horizon=96`，超参参考 `code/DUET/scripts/multivariate_forecast/DUET_unified_seq_len_96.sh`）上跑通原版 `DUET`，记录干净基准的 `mse_norm`、`mae_norm`、峰值显存（MB）与单 Epoch 耗时。

#### 阶段 1：标准化受损观测注入与原版退化下界测试
构建可复现的受损观测包装器（固定随机种子，同时返回受损序列 `x_obs` 与观测掩码 `mask_obs`，其中测试阶段不依赖干净序列）：
- **场景 S1（短时复合扰动）**：30% 随机点缺失（置 0）+ 5% 随机位置叠加 `±4σ` 突发尖峰脉冲；
- **场景 S2（传感器长时连续断连）**：随机固定抽取 30% 的传感器通道，在每个输入窗口最后 48 步（`t=48..95`，即最近半窗）连续置 0 模拟通信中断/掉线，其余通道叠加 10% 随机点缺失；
- **场景 S3（真实传感器缺失实战）**：读取 `datasets/raw_csv/AQShunyi_with_real_NaN.csv` 的真实缺失分布，并在测试窗口叠加 2 个污染物/气象通道末尾 24 步连续断连。
评测并记录以下基线在 S1、S2、S3 下的表现：
1. `Original DUET (Zero-fill)`（原版补零）
2. `Linear-Interp + Original DUET`（历史窗口内因果线性插值/前向填充 + 原版 DUET）

#### 阶段 2：创新点一（鲁棒时间聚类 TCM）实现与四组对齐消融
实现第 3 章核心模块（作用在时间维度）：
1. **因果稳健尖峰检测屏蔽**：基于窗口内非零/已观测点的中位数与 MAD 识别极端尖峰，将其在有效掩码中置为 `0`（整窗全缺失时安全回退为 0 均值、单位方差并标记通道完整度 `r_i = 0` 防除零 `NaN`）；
2. **掩码有效统计 `MaskRevIN` 与掩码核归一化趋势-季节分解**：仅在有效点上计算均值、标准差与滑动平均趋势；
3. **加噪前跨视图稠密软路由自蒸馏**：训练阶段将配对的 `x_clean` 与 `x_obs` 输入，提取路由器在加噪与 Top-K 截断前的稠密分布 `p_clean` 与 `p_corrupt`，加入 `L_route = KL(stop_grad(p_clean) || p_corrupt)`。
**必做消融（在 `Weather` 与 `ETTh1` 的场景 S1 下同骨干公平对比）**：
- `M1: MaskRevIN + 掩码分解（无跨视图对齐）`
- `M2: M1 + 隐表征 MSE 对齐（对标 Merlin 式表征蒸馏）`
- `M3: M1 + 预测输出对齐`
- `M4: M1 + 加噪前稠密软路由 KL 对齐（本文第 3 章完整模块）`
同时计算并对比测试集上 `x_clean` 与 `x_obs` 的 **Top-K 专家路由一致率（Routing Agreement %）**。

#### 阶段 3：创新点二（读写解耦可能性重叠通道聚类 CCM）实现与综合对比
在 `M4` 基础上升级通道交互模块，实现第 4 章核心机制：
1. **读写角色解耦**：
   - **读归属特征 `z_read`**：为每个通道维护可学习全局先验身份嵌入 `E_prior`，按当前窗口有效完整度比率 `r_i` 与局部有效统计/时序表征门控融合（当某通道 `r_i -> 0` 临时断连时，无缝依靠 `E_prior` 维持其在功能簇上的读归属连接）；
   - **写可靠性权重 `w_write`**：由通道有效观测比率 `r_j` 与异常率门控决定，高缺失/断连或强尖峰通道 `w_write -> 0`，严禁其污染簇中心。
2. **可能性/非穷尽可微重叠归属矩阵 `U`**：
   - 采用独立温度缩放 `Sigmoid` 与可学习软阈值截断：`U_{i,k} = ReLU(sigmoid(sim(z_read_i, c_k) / tau) - gamma_k)`；
   - 加入簇原型正交防坍塌损失 `L_ortho = ||C @ C.T - I||_F^2` 与适度重叠稀疏正则（防止退化为全 1 稠密矩阵或全 0 死矩阵）。
3. **写可靠性净化的跨簇同伴恢复**：
   - 先用 `w_write_j * U_{j,k}` 加权聚合健康通道的时序表征得到干净簇原型 `P_k`；
   - 再沿目标通道的读归属 `U_{i,k}` 拉取多簇融合表征，按 `(1 - alpha_i)`（其中 `alpha_i` 随完整度 `r_i` 单调递增）补偿断连/受损通道表征，送入融合预测层。
**必做对比与消融（在 `Weather`、`ETTh1`、`AQShunyi` 的场景 S2 及 S3 下对比）**：
- `Original DUET (Zero-fill)` / `Linear-Interp + DUET`
- `Stage 2 模型 (仅第 3 章模块 + 原版 CCM)`
- `Stage 2 + 行归一化 Softmax 通道聚类 (对标 NeurIPS 2024 CCM 式概率划分)`
- `Stage 2 + 未解耦读写的重叠门控 (断连通道读写同时衰减)`
- `Full Model (Ours: 第 3 章 + 第 4 章读写解耦可能性重叠跨簇恢复)`

#### 阶段 4：生成 3 张开题核心可视化图与汇总报告并 Push 回传
将所有产出整齐保存在新建目录 `experiments_mvp/` 下：
1. `experiments_mvp/tables/`：保存所有实验与消融的原始 `.csv` 结果表；
2. `experiments_mvp/figures/`（英文图例避免字体乱码，分辨率 `300 DPI`）：
   - `fig1_overlapping_membership_heatmap.png`：在 `Weather` 数据集（21 个真实气象通道 + **额外拼接 2 个纯标准高斯随机白噪声假通道 Noise_1, Noise_2**）上训练完整模型，绘制 `(23 通道 × K 簇)` 的重叠隶属度矩阵 `U` 热力图，检验复合气象变量的多簇重叠激活现象，以及 `Noise_1, Noise_2` 是否如期呈现整行近零归属（非穷尽孤立点排斥验证）！
   - `fig2_routing_consistency_bar.png`：原版 DUET vs 表征对齐 vs 软路由对齐在受损输入下的专家路由一致率与 MSE 双轴对比图；
   - `fig3_block_missing_forecast_curve.png`：展示某传感器通道在历史窗口后 48 步完全断连置零时，真实历史/未来波形 vs 原版 DUET 预测波形 vs 本文完整模型跨簇恢复预测波形的直观对比图。
3. `experiments_mvp/MVP_实验结果汇总报告.md`：撰写结构清晰的中文实验报告，完整汇总硬件配置、超参数、Stage 0–3 所有真实指标表格、关键结论以及任何值得注意的实验现象。
4. 执行 `git status` 检查无超大权重文件后，分步或统一 `git add`、`git commit` 并执行 `git push origin main` 回传远程仓库！
```
