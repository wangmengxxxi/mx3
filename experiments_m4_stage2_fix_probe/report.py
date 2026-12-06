"""Chinese report assembled from locked ledgers; no training or evaluation."""
import json
import numpy as np
import pandas as pd
from registry import *
from analysis import table
def pct(v):return f'{v*100:+.3f}%'
def render(a,rows,st):
    by={r['id']:r for r in rows};old=pd.read_json(BASE/'runs/epochs.jsonl',lines=True);new=pd.read_json(OUT/'epochs.jsonl',lines=True)
    front=key('AQBeijing66','O2',2021,'M4_Cluster_Full');oe=old[old.key==front];ne=new[new.key==front]
    ledger=json.loads((OUT/'registry'/f'{front}.train.json').read_text(encoding='utf-8'))
    front_rows=a.frame[(a.frame.dataset=='AQBeijing66') & (a.frame.scenario=='O2') & (a.frame.seed==2021)].set_index('model')
    old_dense=json.loads((BASE/'runs/registry'/f'{key("AQBeijing66","O2",2021,"M4_Dense_Exact")}.test.json').read_text(encoding='utf-8'))['metrics']
    old_gap=float(front_rows.loc['old:M4_Cluster_Full','mse']/old_dense['mse']-1)
    old_healthy=float(front_rows.loc['old:M4_Cluster_Full','healthy_mse']/front_rows.loc['M2_Ch3_SlowBase','healthy_mse']-1)
    new_healthy=float(front_rows.loc['M4_Cluster_Full','healthy_mse']/front_rows.loc['M2_Ch3_SlowBase','healthy_mse']-1)
    ref=float(ne.loc[ne.epoch==ledger['stage1_best_epoch'],'rec'].iloc[0]);ratio=float(ne.loc[ne.stage=='Stage2','rec'].max()/ref)
    oldratio=float(oe.loc[oe.stage=='Stage2','rec'].max()/oe.loc[oe.epoch==4,'rec'].iloc[0])
    active=st.groupby('model').active_clusters.mean();active_gain=float(active['M4_Cluster_Full']-active['M4_Cluster_Hard'])
    verdicts=[
        dict(判据='F1：前六站衔接修复',裁定='通过' if ratio<2 and by['F1_old_mse']['passes'] and by['F1_dense_mse_NI']['passes'] else '未完全通过',证据=f"Stage2/Stage1 rec 最大比 {ratio:.3f}（旧 {oldratio:.3f}）；对旧版 MSE {pct(by['F1_old_mse']['relative_change'])}；对 Dense {pct(by['F1_dense_mse_NI']['relative_change'])}；须同时满足显著改善与 1.5% 非劣"),
        dict(判据='F2：七单元相对 Dense',裁定='总体 MSE 非劣通过' if by['F2_mse_NI']['passes'] else '总体 MSE 非劣未通过',证据=f"MSE {pct(by['F2_mse_NI']['relative_change'])}；fault {pct(by['F2_fault_mse']['relative_change'])}；healthy {pct(by['F2_healthy_mse']['relative_change'])}；关系参数节省 {(1-2530/4422)*100:.3f}%"),
        dict(判据='F3：八单元相对 M2 主效应',裁定='通过' if by['F3_fault_mse']['passes'] and by['F3_mse']['passes'] else '未完全通过',证据=f"fault {pct(by['F3_fault_mse']['relative_change'])}；MSE {pct(by['F3_mse']['relative_change'])}；两个终点均须 Holm p<0.05"),
        dict(判据='F4：八单元健康通道',裁定='0.5% 非劣通过' if by['F4_healthy_NI']['passes'] else '0.5% 非劣未通过',证据=f"healthy {pct(by['F4_healthy_NI']['relative_change'])}；95% CI [{pct(by['F4_healthy_NI']['relative_ci_low'])}, {pct(by['F4_healthy_NI']['relative_ci_high'])}]"),
        dict(判据='F5：四结构单元软 vs 硬',裁定='通过' if by['F5_fault']['passes'] and active_gain>0 else '未完全通过',证据=f"fault {pct(by['F5_fault']['relative_change'])}；平均活跃簇差 {active_gain:+.3f}；coupling_margin 见结构表，未预设其显著性门槛")]
    recommend=by['F3_fault_mse']['passes'] and by['F3_mse']['passes'] and by['F4_healthy_NI']['passes'] and by['F2_mse_NI']['passes']
    narrative=('建议将此修复包合入第 4 章候选最终训练协议；其主效应、健康通道约束与相对稠密图非劣要求得到本次主检验支持。' if recommend else '不建议据本次结果直接将此修复包定为第 4 章最终训练协议：预注册主效应、健康通道约束或相对稠密图非劣要求尚未全部获得支持。可以保留其工程修正价值，但不得以“聚类已平反”替代统计裁定。')
    full_diagnostics=[r for r in a.diagnostics if r['model']=='M4_Cluster_Full']
    full66=[r for r in full_diagnostics if r['dataset'].startswith('AQBeijing')]
    phase_caveat=f"必须保留的限制：{sum(r['selected_stage']=='Stage1' for r in full66)}/{len(full66)} 个 66 通道 Full 最终均由验证集选择 Stage 1 最佳权重；只有 Weather Full 选择了 Stage 2。因此本次支持的是包含 M2 热启动与验证保底机制的完整修复包，不支持声称 Stage 2 联合微调本身已在 66 通道网络带来预测增益。重构损失稳定并不等于验证误差平稳下降。"
    report=['# 第四章：M2 热启动与 Stage 2 修复验证报告\n',narrative+'\n',phase_caveat+'\n',
        f"24/24 唯一任务完成，其中 4 个第 3 章前置补齐、20 个第 4 章新训；所有已有第 3 章模型仅验证哈希并复用账本。前六站 Full 相对旧 Full 的总体 MSE 变化为 {pct(by['F1_old_mse']['relative_change'])}，七单元 Full 相对新 Dense 为 {pct(by['F2_mse_NI']['relative_change'])}。以下差值均保留正负号，负值表示误差降低。\n",
        '## 1. 实验边界与可审计协议\n',
        '本实验只修改训练衔接，未修改模型源码。models.py、inherited_models.py、data.py、protocol.py、augmentation.py、ctf_adapter.py 与 option1_confirm 的 SHA-256 完全相同；第 3 章补齐调用逐字节复制的 legacy_runner.py 原 train/evaluate_once。M4 初始化公式原样保留，随后按要求覆盖同键 M2 的 base 全部状态与 tau_raw。所有 M4 使用同一学习率、损失、增强、早停和验证选择规则。\n',
        'Stage 1：4 轮，base 冻结并 eval，Adam(lr=0.002)，loss=rec+0.15·obs_rec+0.05·struct。进入 Stage 2 前恢复验证 MAE 最低的 Stage 1 状态。Stage 2：最多 8 轮，关系参数 E/P/gamma 或 A/gamma 的 lr=5e-5，其他协同参数 lr=2e-4，base lr=1e-4，Adam eps=1e-5；loss=task+penalty.mean()+0.50·rec+0.10·obs_rec+0.05·struct，patience=3。增强概率 0.50、块长 32–96、随机种子规则与原实验一致，梯度裁剪 5。最终在 Epoch 0、Stage 1、Stage 2 全部候选中按最小验证 MAE 锁定，平局取最早轮。\n',
        '最终共有 24 个唯一完成任务、25 次正式训练尝试和 24 次测试。唯一例外是 Weather Dense：首次在 Stage 1 结束后、Stage 2 和测试之前，被新增路由诊断错误中断（误以为存在 memberships 方法即可用于 Dense，而 Dense 无 E/P）。用户明确批准一次工程重启，诊断条件由检查 memberships 改为检查 E；训练公式、超参数和预注册检验均未改变。失败训练令牌、日志、原始逐轮记录永久保存在 runs/audit/failed_attempt_1/，源码初始与修正后哈希均保留。其余任务均只有一次训练尝试，所有任务均只有一次测试，未因测试表现调参或重跑。该例外必须如实披露，不能称原始“24 次训练尝试”要求完全满足。\n',
        '固定 Stage 1 最佳检查点与最终检查点在同一次测试会话中诊断评分；若相同则复用预测，不依据诊断或测试指标再选模型。冒烟独立且不调用测试评估。首次冒烟仅覆盖 Stage 1，因此未提前发现上述 Stage 2 诊断接口问题；修正后另做无梯度的三变体接口检查。\n',
        '| 66 通道结构 | 关系参数 | 协同总参数 |\n| --- | --- | --- |\n| Dense | 4,422 | 53,132 |\n| Hard | 2,530 | 77,112 |\n| Full | 2,530 | 77,112 |\n',
        '42.786% 的节省仅指关系参数，不能推广为协同总参数或总模型参数节省；聚类协同总参数反而较多。前置门禁的未来篡改与跨起点隔离均为逐字节误差 0，并验证 M2 base/tau 热启动一致、Stage 1 base 冻结一致和 Stage 2 恢复哈希一致。\n',
        '## 2. 修复前后逐轮曲线\n',
        '以下为 AQBeijing66 × O2 × seed 2021。训练 rec 是该轮随机增强批次上 smooth-L1 重构项的均值，不是同一固定输入上的重构误差；obs_rec 约束的是原实现 collab=raw+ratio·anchor，而非另行新增的 raw 直接监督。旧实验未记录 obs_rec，显示为缺失。\n']
    report.append('![前六站修复前后逐轮曲线](runs/tables/front_training_curves.png)\n')
    curves=[]
    for kind in ['M4_Dense_Exact','M4_Cluster_Full']:
        tag=key('AQBeijing66','O2',2021,kind)
        for version,frame in [('旧协议',old),('新协议',new)]:
            for r in frame[frame.key==tag].to_dict('records'):
                curves.append(dict(模型=kind,协议=version,轮次=r['epoch'],阶段=r['stage'],rec=r['rec'],obs_rec=r.get('obs_rec'),val_mae=r['val_mae']))
    cf=pd.DataFrame(curves);cf.to_csv(OUT/'tables/front_epoch_curves.csv',index=False)
    report += [table(cf[cf['轮次'].between(4,7)]),f"新 Full 最佳 Stage 1 为第 {ledger['stage1_best_epoch']} 轮，最终选择第 {ledger['best_epoch']} 轮（{ledger['selected_stage']}）。所有 Stage 2 轮 rec / 恢复候选对应训练轮 rec 的最大比为 {ratio:.3f}；旧协议相对第 4 轮的最大比为 {oldratio:.3f}。预注册描述性稳定阈值为 <2，并非显著性检验。\n",
        f"前六站同键 Full 相对 Dense 的总体 MSE 差距：旧协议 {pct(old_gap)} → 新协议 {pct(by['F1_dense_mse_NI']['relative_change'])}。Full 相对 M2 的健康通道 MSE 变化：旧版 {pct(old_healthy)} → 新版 {pct(new_healthy)}（正号明确表示恶化；目标说明中的负增益需转换为正退化）。\n",'完整逐轮记录：\n',table(cf),
        '## 3. 完整指标表：两套 66 通道网络、RealBlock 与 Weather\n',
        '所有 MSE 按有限标签计分。Mean ± Std 使用种子间样本标准差（ddof=1），只有一个种子时不伪造 Std。旧前六站 Full 的 2022/2023 未运行，Hard 仅运行结构单元 seed 2021；因此每行明确 n，不能将其单种子数值视为三种子均值。\n']
    summaries=[]
    for (ds,sc,m),g in a.frame.groupby(['dataset','scenario','model'],sort=False):
        row=dict(数据集=ds,场景=sc,模型=m,n=len(g),种子=','.join(map(str,sorted(g.seed))))
        for metric in ['mse','fault_mse','healthy_mse']:
            row[metric]=f'{g[metric].mean():.6f} ± {g[metric].std(ddof=1):.6f}' if len(g)>1 else f'{g[metric].iloc[0]:.6f}（单种子）'
        summaries.append(row)
    summary=pd.DataFrame(summaries);summary.to_csv(OUT/'tables/mean_std.csv',index=False)
    report += [table(summary),'### 逐单元原始指标与验证选择\n',table(a.frame.drop(columns=['train_seconds'])),'### 固定 Stage 1 与最终候选的诊断对比\n',table(pd.DataFrame(a.diagnostics)),
        '阶段诊断只用于解释变化。没有以测试结果回退检查点，也没有把旧固定 epoch4 与新验证最佳 Stage 1 当作相同选择规则。\n',
        '## 4. 配对块 Bootstrap 与 F1–F5 预注册裁定\n',
        '固定 10,000 次 circular moving-block Bootstrap，块长 384 个原始时间步（测试 stride=8，对应连续 48 个预测起点）。每个 dataset/scenario 内跨模型、跨种子共享起点抽样，各 dataset/scenario 独立抽样；汇总时单元等权。按分子/有效计数重算 MSE，保留缺失标签与故障分母，未对重叠预测点做独立抽样。跨种子共享时间抽样防止把同一时段当成独立时间样本，但 CI 仍是对这些固定种子和固定站点的条件时间不确定性，不能代表任意新种子或新站点泛化。\n',
        '差值定义为新 Full − 基线；相对差值为 new/base−1，先在每单元计算再等权平均。95% CI 为未校正的双侧百分位区间；所有 9 个预注册主检验统一 Holm 校正，p 使用带 +1 的 bootstrap 符号尾概率。优效和非劣为单侧（H0: 相对变化≥阈值），F2 fault/healthy 为相对零差的双侧检验。非劣阈值 F1=1.5%、F2=1.0%、F4=0.5%；只有均值落入容差不能称为统计非劣。F3/F4 的“全部单元”预定义为七个 66 通道单元加 Weather，共 8 个；F5 为四个结构单元。\n',table(pd.DataFrame(verdicts))]
    primary=[]
    for r in rows:
        primary.append(dict(检验=r['id'],单元=r['cells'],指标=r['metric'],相对变化=pct(r['relative_change']),相对95CI=f"[{pct(r['relative_ci_low'])}, {pct(r['relative_ci_high'])}]",绝对差=r['difference'],绝对95CI=f"[{r['difference_ci_low']:+.6f}, {r['difference_ci_high']:+.6f}]",p=r['p'],Holm_p=r['p_holm'],阈值=pct(r['threshold']),检验通过=r['passes']))
    report += [table(pd.DataFrame(primary)),
        'F2 的 fault/healthy 双侧“通过”仅表示检出非零差异，方向必须结合正负号解释，不自动代表 Full 占优。主检验以外的逐单元比较仅作描述，详见 descriptive_pairs.csv；未加入主检验族或用来替换失败的预注册终点。\n',
        '## 5. 软重叠与硬聚类结构诊断\n',table(st),
        '活跃簇定义为成员权重列和严格大于 0；死簇为零列。coupling_margin=跨站同要素平均 (U Uᵀ) − 跨站不同要素平均 (U Uᵀ)，排除同站通道对，使用包含 gamma 门控的原始隶属度。Weather 没有站点×要素对应关系，记为不适用；不人为构造映射。Full 的 coupling_margin 在两个 O2 结构单元低于 Hard，在 RealBlock 高于 Hard，因此不支持“所有结构指标均占优”。该结构指标为描述性证据，不由预测误差优势自动推出。\n']
    route=[]
    for tag,g in new[new.stage=='Stage2'].groupby('key'):
        if 'route_change_fraction' in g and g.route_change_fraction.notna().any():route.append(dict(任务=tag,最大路由支持变化比例=float(g.route_change_fraction.max())))
    report += ['### 极小关系学习率下的实际路由变化\n',table(pd.DataFrame(route)),
        '比例指相对恢复的 Stage 1 最佳状态，N×K 隶属度支持矩阵发生改变的条目占比。lr=5e-5 是小步微调，不是冻结关系参数；若该比例非零，就不能声称“锁死”离散 top-k。并且本实验没有单独操纵锚点或各个修复因素，不能据整体改善认定某一因素是唯一根因。\n',
        '## 6. 数据语义、限制与最终建议\n',phase_caveat+'\n',
        'RealBlock 完全沿用 option1_confirm 的定义：源数据保留原生 NaN，同时仅在测试区间追加可核验的人工块遮挡；fault 指标要求整段未来有限标签。真正原生缺失处没有真值，因此本实验不能直接报告原生 NaN 的重构准确率，也不能把该场景描述成纯原生缺失的有真值评测。\n',
        '验证评分仍沿用原实验的批量 forward；测试评分沿用逐起点 predict_causal，因此两者数值不能混同。没有增加训练预算以追求测试优势；唯一经用户批准的工程重启已在第 1 节披露。没有重训或重测已锁定旧模型，缺失历史任务在表中如实保留。该实验联合更改热启动、Stage 1 恢复、学习率/Adam eps 与损失权重，只能评价修复包整体，不能分离每项修正的因果贡献。\n',narrative+'\n',
        '## 7. 文件与完整性审计\n']
    audit=json.loads((OUT/'audit/protected_final.json').read_text(encoding='utf-8'));runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'))
    report += [f"历史保护清单 {audit['files']} 个文件，开跑前后 SHA-256 全量比较 unchanged={audit['unchanged']}；changed/added/removed={len(audit['changed'])}/{len(audit['added'])}/{len(audit['removed'])}。训练阶段耗时 {runtime['execution_seconds']/60:.2f} 分钟（含各任务进程启动、数据准备、测试和最终哈希核验）。\n",
        '- protected_before.json / protected_after.json：历史文件全量清单。\n- gate_results.json：门禁、热启动验证与 1-epoch 冒烟。\n- runs/preregistered_protocol.json / config.json / matrix.json：预注册协议和 24 任务矩阵。\n- runs/audit/source_lock.json：冻结训练源码哈希；legacy_runner.py 为未改动的旧 runner。\n- runs/registry/：24 对独占训练/测试令牌；runs/cache/：最终与阶段诊断检查点。\n- runs/epochs.jsonl：逐轮损失、验证误差、学习率与路由诊断。\n- runs/primary9.json：Holm 主检验；runs/audit/*bootstrap_indices.npz：可复现抽样索引。\n- runs/tables/：完整指标、Mean±Std、阶段诊断、逐单元差值与结构表。\n- runs/audit/analysis_inputs.json：本次统计读取的检查点、评分及索引哈希。\n']
    (HERE/'第四章_M2热启动与Stage2修复验证报告.md').write_text('\n'.join(report),encoding='utf-8')
    write_json(OUT/'report_audit.json',dict(tasks=24,training_attempts=25,authorized_engineering_restarts=1,test_passes=24,primary_hypotheses=9,bootstrap_replicates=10000,protected=audit['unchanged'],recommended=bool(recommend),verdicts=verdicts,front_rec_ratio=ratio,old_front_rec_ratio=oldratio))
    print(json.dumps(dict(recommended=bool(recommend),verdicts=verdicts),ensure_ascii=False,indent=2))
