核心结论先行： 本实验不修改 M4_Cluster_Full（门控软重叠通道聚类）的任何一行网络结构、隶属度公式或模型参数量——完全保留你最初设定的纯门控软重叠通道聚类 + DUET 双聚类主干（66 通道关系参数仍为 2,530，较稠密图节省 42.79%）。\
\
为什么要跑这组 24 任务快速验证？ 经逐行核查 experiments_option1_confirm/runs/epochs.jsonl 与 run_experiment.py，此前前六站 AQBeijing66 O2 上 M4_Cluster_Full 总体 MSE 比 M4_Dense_Exact 高 6.14%（且无论换图引导、谱初始化还是子空间都卡在 \~6%）的真实根因并非聚类模型不如稠密图（事实上在 Stage 1 第 4 轮结束时，M4_Cluster_Full 的验证误差 0.55768 和重构损失 0.11089 均优于 M4_Dense_Exact 的 0.55830 和 0.11161！），而是 run_experiment.py 存在 3 处两阶段训练衔接 Bug：\
1\. 热启动错位：M4\_\* 加载的是 M1_Ch3_Clip 主干（前六站第 3 轮即早停，健康通道 MSE 高达 0.7366），而非第 3 章真正的完整模型 M2_Ch3_SlowBase（健康通道 MSE 已达 0.6832）；\
2\. Stage 2 丢失 obs_rec 导致在线锚点 anchor 失控：第 5 轮进入 Stage 2 时删除了 obs_rec（0.15 -> 0）并将 rec 权重砍至 0.15、struct 砍至 0.005，导致 raw 在已观测点（m=1）失去约束，破坏了 anchor = mean((x - raw)\*m)，使重构误差从第 4 轮的 0.1109 暴涨 4 倍至 0.4283 -> 0.4734；\
3\. Stage 2 新建零动量 Adam(lr=0.0008) 打翻离散 topk 簇路由：零二阶动量的首步大步长扰动了单位化嵌入 (E, P)，导致 score.topk(top_m) 离散簇索引跳变，将通道特征送入未适配的簇空洞卷积核，迫使聚类模型退回未微调主干的 Stage 1，90.5% 的总误差落差来自未更新的健康通道。\
你是严谨的时间序列实验工程师。请在当前工作区下新建独立目录 experiments_m4_stage2_fix_probe/，在不修改任何历史目录、不修改 M4_Cluster_Full / M4_Cluster_Hard / M4_Dense_Exact 网络前向公式与参数规模的前提下，仅修复“第 3→4 章热启动衔接与 Stage 2 稳态微调协议”，完成 24 个唯一任务（预计耗时 25\~35 分钟） 的严格对比验证。\
1\. 只读保护所有既有目录：code/、datasets/ 及此前全部 experiments\_\* 目录一律只读，开跑前后执行 SHA-256 清单核验。\
2\. 网络结构 100% 不变：ChannelCollaborator（M4_Dense_Exact、M4_Cluster_Hard、M4_Cluster_Full）的网络结构、初始化、前向计算 forward、memberships、structure_loss 与 experiments_option1_confirm/ 逐行完全一致（断言 66 通道 M4_Cluster_Full 关系参数严格等于 2,530、协同总参数 77,112；M4_Dense_Exact 关系参数 4,422、协同总参数 53,132）。\
3\. 只读复用已锁定的第 3 章检查点与评分账本：      \
&#x20;  \- 对于 experiments_option1_confirm/runs/ 中已存在的 M1_Ch3_Clip 与 M2_Ch3_SlowBase 检查点及测试评分 CSV，验证 SHA-256 后直接只读加载热启动与统计对比，严禁重复训练或重测旧模型；\
&#x20;  \- 仅 AQBeijing66 × O2 在 seed ∈ {2022, 2023} 下此前未训练过 M1_Ch3_Clip 与 M2_Ch3_SlowBase（共 4 个前置任务），按 experiments_option1_confirm 完全相同的第 3 章规则先补齐这 4 个前置模型并锁定。\
4\. 单次训练、单次测试独占令牌：本目录全部 24 个新增唯一任务各自独占创建 .train.json 与 .test.json 令牌，禁止根据测试表现调参或重跑。\
所有本次新训的第 4 章模型（M4_Dense_Exact、M4_Cluster_Hard、M4_Cluster_Full，采用完全相同的训练规则以保证 100% 公平！）均执行以下三步衔接流程：\
1\. Step 0（继承第 3 章完整模型 M2_Ch3_SlowBase 热启动）：      \
&#x20;  \- 从同一 (dataset, scenario, seed) 已锁定的 M2_Ch3_SlowBase 检查点加载 model.base 全部权重，并将 M2_Ch3_SlowBase 学得的 collab.tau_raw 拷入 model.collab.tau_raw；\
&#x20;  \- 在未执行任何梯度更新前，记录 Epoch 0 的验证集 val_mae 作为保底候选。\
2\. Step 1（Stage 1：Epoch 1..4，冻结 model.base 训协同重构）：      \
&#x20;  \- 冻结 model.base 参数并置 model.base.eval()；\
&#x20;  \- 优化器：Adam(model.collab.parameters(), lr=0.002)，梯度裁剪 5.0，共享批次块遮挡增强（O2 / RealBlock 概率 0.50，块长 32\~96，种子规则同 option1_confirm）；\
&#x20;  \- 损失函数：loss = rec + 0.15 \* obs_rec + 0.05 \* struct（保持原样）；\
&#x20;  \- 关键衔接修复 A：记录 Epoch 1..4 中验证集 val_mae 最低的最佳 Stage 1 权重 best_stage1_state（而非盲目使用可能已轻微过拟合的第 4 轮末尾权重），在进入 Stage 2 前执行 model.load_state_dict(best_stage1_state)！\
3\. Step 2（Stage 2：Epoch 5..12，稳态联合微调，锁死离散簇跳变与锚点漂移）：      \
&#x20;  \- 解冻 model.base 参数；\
&#x20;  \- 关键衔接修复 B（保护离散 topk 簇拓扑不被零动量冲击打翻）：在 Stage 2 中，对已由 Stage 1 收敛成型的簇关系/图结构参数（即 M4_Cluster\_\* 的 E, P, gamma 以及 M4_Dense_Exact 的 A, gamma——公平起见所有 M4 变体的关系矩阵参数采用相同规则！）设为极小微调学习率 lr=0.00005（5e-5），对 collab 其余连续编解码/卷积参数设为温和学习率 lr=0.0002，对 model.base 设为 lr=0.0001（Adam 设 eps=1e-5 抑制首步零二阶矩除零放大）；\
&#x20;  \- 关键衔接修复 C（保留观测点锚点约束与结构先验）：Stage 2 损失函数保留 obs_rec 与 struct 权重不衰减： loss = task + penalty.mean() + 0.50 \* rec + 0.10 \* obs_rec + 0.05 \* struct （防止 raw 在 m=1 位置漂移破坏 anchor 偏置）；\
&#x20;  \- 早停 patience = 3，最终在 Epoch 0、Stage 1 (1..4)、Stage 2 (5..12) 全部候选轮次中严格按最小验证集 val_mae 锁定唯一检查点（并同时保存固定 Stage 1 最优检查点的诊断评估用于阶段对比）。\
1\. 前置补齐（4 个任务）：      \
&#x20;  \- AQBeijing66 × O2，seed ∈ {2022, 2023}，按 option1_confirm 原规则补齐 {M1_Ch3_Clip, M2_Ch3_SlowBase}（2 × 2 = 4 个）。\
2\. 核心结构四单元平反对比（seed = 2021，12 个任务）：      \
&#x20;  \- 四个结构单元：Weather × O2、AQBeijing66 × O2（前六站开发集）、AQBeijing_Heldout66 × O2（后六站确认集）、AQBeijing_Heldout66 × RealBlock（原生真实遮挡）；\
&#x20;  \- 每个单元运行修复衔接协议后的全部 3 个第 4 章结构模型：{M4_Dense_Exact, M4_Cluster_Hard, M4_Cluster_Full}（4 × 3 = 12 个）。\
3\. 两套 66 通道大网 3 随机种子稳健性对比（seed ∈ {2022, 2023}，8 个任务）：      \
&#x20;  \- 在 AQBeijing66 × O2 与 AQBeijing_Heldout66 × O2 上，对 seed ∈ {2022, 2023} 运行修复协议后的 {M4_Dense_Exact, M4_Cluster_Full}（2 × 2 × 2 = 8 个，结合 seed=2021 构成两套 66 通道网络共 6 个独立种子单元 的 Cluster vs Dense 完整正面对决！）。\
1\. 前置门禁（gates.py）：验证未来篡改逐字节误差 0、跨起点隔离误差 0、与 option1_confirm 参数量逐项完全相等、M2 热启动权重哈希一致，并通过 1-epoch 冒烟（不触碰测试集）。\
2\. 10,000 次配对块 Bootstrap（块长 384 原始时间步），主检验族仅包含以下预注册判据并执行 Holm 校正：      \
&#x20;  \- F1（前六站 Stage 2 爆炸修复验证）：在 AQBeijing66 × O2 (seed=2021) 上，检查 Stage 2 训练过程 rec 损失是否消除此前 400% 暴涨现象，且修复后 M4_Cluster_Full 相对原 option1_confirm 同键总体 MSE 显著下降、相对同协议 M4_Dense_Exact 的总体 MSE 差距由 6.14% 收敛至实用持平范围（如 ≤ 1.5%）。\
&#x20;  \- F2（66 通道全网 6 种子单元 + RealBlock 共 7 单元对稠密图对比）：汇总 AQBeijing66 × O2 (3种子) + AQBeijing_Heldout66 × O2 (3种子) + AQBeijing_Heldout66 × RealBlock (1种子) 共 7 个 66 通道单元，汇报 M4_Cluster_Full（省 42.79% 关系参数）相对同协议 M4_Dense_Exact 的总体 mse、fault_mse、healthy_mse 平均差值与 95% CI（验证在节省 42.79% 关系参数下，总体 MSE 退化 ≤ 1.0%，且考察 fault_mse 是否持平或占优）。\
&#x20;  \- F3（第 4 章相对第 3 章 M2_Ch3_SlowBase 主效应复核）：在上述全部单元上，复核修复后 M4_Cluster_Full 相对 M2_Ch3_SlowBase 的 fault_mse 与总体 mse 净增益是否显著大于 0（Holm p < 0.05）。\
&#x20;  \- F4（健康通道无损复核）：全部新跑 M4_Cluster_Full 单元相对 M2_Ch3_SlowBase 的 healthy_mse 平均退化 ≤ 0.5%（重点检查前六站此前 -5.91% 的健康通道恶化是否消除）。\
&#x20;  \- F5（软重叠 vs 硬聚类结构优势）：在 4 个结构单元上对比修复后 M4_Cluster_Full vs M4_Cluster_Hard 的 fault_mse、活跃簇数（死簇数）与跨站同要素耦合 coupling_margin。\
运行完成后输出中文报告 experiments_m4_stage2_fix_probe/第四章_M2热启动与Stage2修复验证报告.md，必须包含：\
1\. 修复前后逐轮训练曲线对比表（直观展示 AQBeijing66 O2 第 4→7 轮 rec 与 val_mae 从“爆炸退回 Stage 1”到“平稳收敛”的变化）；\
2\. 两套 66 通道大网（3 种子 Mean ± Std）+ RealBlock + Weather 完整对比表（同表列出 M2_Ch3_SlowBase、旧版 M4_Cluster_Full、新同协议 M4_Dense_Exact、新 M4_Cluster_Hard、新 M4_Cluster_Full）；\
3\. F1 \~ F5 预注册裁定表与客观结论（如实保留所有正负差值，明确说明修复是否应合入第 4 章最终训练协议）。