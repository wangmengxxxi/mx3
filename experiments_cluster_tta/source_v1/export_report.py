"""Every report value is derived from committed raw per-origin/epoch logs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(__file__).resolve().parent
LABELS={'S3_Base':'Static S3','TTA_Naive_K1':'Naive K=1',
        'TTA_Robust_K1':'Robust K=1','TTA_Cluster_Full':'Cluster K=6'}
DATASETS=['ETTh1','Weather','AQShunyi']

def jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]

def bootstrap(ref, full, block, weights, seed=2021):
    """Paired circular moving-block bootstrap; CI is conditional on this training seed."""
    assert len(ref)==len(full)
    rng=np.random.default_rng(seed); n=len(ref); results=[]
    for _ in range(2000):
        starts=rng.integers(0,n,int(np.ceil(n/block)))
        ids=((starts[:,None]+np.arange(block))%n).ravel()[:n]
        ref_se=(ref[ids]*weights[ids]).sum()
        full_se=(full[ids]*weights[ids]).sum()
        results.append(100*(ref_se-full_se)/ref_se)
    return np.percentile(results,[2.5,97.5])

def main():
    metrics=pd.read_csv(OUT/'tables'/'metrics.csv')
    curves=pd.read_csv(OUT/'tables'/'rolling_errors.csv')
    acts=pd.read_csv(OUT/'tables'/'activations.csv')
    epochs=pd.DataFrame(jsonl(OUT/'logs'/'epochs.jsonl'))
    audit=pd.DataFrame(jsonl(OUT/'logs'/'audit.jsonl'))
    conf=json.loads((OUT/'logs'/'run_config.json').read_text())
    records=jsonl(OUT/'logs'/'data.jsonl')
    assert len(records)==6
    manifest=[]
    for record,(dataset,scenario) in zip(records,((d,s) for d in DATASETS for s in ['C1','C2'])):
        manifest.append(dict(record, dataset=dataset, scenario=scenario))
    (OUT/'logs'/'data_manifest.json').write_text(json.dumps(dict(
        binding='Raw records bound by the fixed run loop order; original data.jsonl preserved.',
        records=manifest),indent=2),encoding='utf-8')
    assert len(metrics)==36 and not metrics.duplicated(['dataset','scenario','model']).any()
    assert np.isfinite(metrics[['mse','mae']]).all().all()
    assert audit.backbone_bitwise_unchanged.all() and not audit.backbone_has_grad.any()
    assert (audit.max_target_end_minus_t<=0).all()
    pd.DataFrame(epochs).to_csv(OUT/'tables'/'epochs.csv',index=False)
    training_summary=epochs.groupby(['dataset','scenario','model']).agg(
        trained_epochs=('epoch','max'),selected_epoch=('best_epoch','last'),
        train_windows=('train_windows','first'),validation_windows=('validation_windows','first'),
        training_seconds=('seconds','sum')).reset_index()
    assert len(training_summary)==18
    training_summary.to_csv(OUT/'tables'/'training_summary.csv',index=False)
    comparisons=[]; acceptance=[]
    for dataset in DATASETS:
        for scenario in ['C1','C2']:
            cell=metrics.query('dataset==@dataset and scenario==@scenario').set_index('model')
            trace=curves.query('dataset==@dataset and scenario==@scenario')
            pivot=trace.pivot(index='origin',columns='model',values='window_mse')
            count=trace.pivot(index='origin',columns='model',values='count')
            assert (count.eq(count.iloc[:,0],axis=0)).all().all()
            assert not pivot.isna().any().any()
            improvements={}
            for ref in ['B1','S3_Base','TTA_Naive_K1','TTA_Robust_K1']:
                improve=100*(cell.loc[ref,'mse']-cell.loc['TTA_Cluster_Full','mse'])/cell.loc[ref,'mse']
                low,high=bootstrap(pivot[ref].to_numpy(),pivot.TTA_Cluster_Full.to_numpy(),
                                   48 if scenario=='C1' else 2, count.iloc[:,0].to_numpy())
                comparisons.append(dict(dataset=dataset,scenario=scenario,reference=ref,
                    cluster_mse_improvement_pct=improve,ci95_low=low,ci95_high=high,
                    significant_better=low>0,bootstrap_replicates=2000,
                    bootstrap_block_origins=48 if scenario=='C1' else 2))
                improvements[ref]=(improve,low,high)
            s3gain=100*(cell.loc['B1','mse']-cell.loc['S3_Base','mse'])/cell.loc['B1','mse']
            def verdict(ref):
                value,low,high=improvements[ref]
                return f'{value:+.2f}% [{low:+.2f}, {high:+.2f}]'
            acceptance.append(f'| {dataset} | {scenario} | {"胜" if s3gain>0 else "负"} ({s3gain:+.2f}%) | {verdict("B1")} | {verdict("TTA_Naive_K1")} | {verdict("TTA_Robust_K1")} |')
    comp=pd.DataFrame(comparisons); comp.to_csv(OUT/'tables'/'paired_bootstrap.csv',index=False)
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2})
    fig,axes=plt.subplots(3,2,figsize=(13,10),constrained_layout=True)
    for i,dataset in enumerate(DATASETS):
        for j,scenario in enumerate(['C1','C2']):
            ax=axes[i,j]
            for model,label in LABELS.items():
                trace=curves.query('dataset==@dataset and scenario==@scenario and model==@model')
                ax.plot(pd.to_datetime(trace.date),trace.cumulative_mse,label=label,lw=1.3)
            ax.set_title(dataset+' / '+scenario); ax.set_ylabel('Cumulative normalized MSE')
            ax.tick_params(axis='x',rotation=25)
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT/'figures'/'cumulative_error.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(6,2,figsize=(15,15),constrained_layout=True)
    heat=[]
    for row,(dataset,scenario) in enumerate((d,s) for d in DATASETS for s in ['C1','C2']):
        subset=acts.query('dataset==@dataset and scenario==@scenario')
        for col,group in enumerate(['hour','month']):
            matrix=subset.groupby(group)[[f'cluster_{k}' for k in range(6)]].mean().T
            ax=axes[row,col]; im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=1,cmap='magma')
            ax.set_xticks(range(len(matrix.columns)),matrix.columns)
            ax.set_yticks(range(6),[f'K{k}' for k in range(6)])
            ax.set_title(f'{dataset} / {scenario}: mean soft weight by {group}')
            ax.grid(False)
            for key,series in matrix.items():
                for k,value in enumerate(series): heat.append(dict(dataset=dataset,scenario=scenario,group=group,bin=key,cluster=k,mean_weight=value))
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Mean membership weight',shrink=.5)
    fig.savefig(OUT/'figures'/'cluster_activation_heatmap.png',dpi=180); plt.close(fig)
    pd.DataFrame(heat).to_csv(OUT/'tables'/'heatmap_source.csv',index=False)
    started=pd.Timestamp(conf['started_utc']); ended=pd.Timestamp(conf['completed_utc'])
    seconds=(ended-started).total_seconds()
    all_sig=comp.query("reference=='B1'").significant_better.all()
    all_robust=comp.query("reference=='TTA_Robust_K1'").significant_better.all()
    all_naive=comp.query("reference=='TTA_Naive_K1'").significant_better.all()
    s3wins=sum(metrics.query("model=='S3_Base'").mse.to_numpy() <= metrics.query("model=='B1'").mse.to_numpy())
    pivot_mse=metrics.pivot(index=['dataset','scenario'],columns='model',values='mse')
    robust_over_naive=int((pivot_mse.TTA_Robust_K1 < pivot_mse.TTA_Naive_K1).sum())
    cluster_over_robust=int((pivot_mse.TTA_Cluster_Full < pivot_mse.TTA_Robust_K1).sum())
    cluster_over_static=int((pivot_mse.TTA_Cluster_Full < pivot_mse.S3_Base).sum())
    sig_cluster_robust=int(comp.query("reference=='TTA_Robust_K1'").significant_better.sum())
    lines=['# 方案一：30 分钟可行性探测真实报告','',
        '| 数据集 | 场景 | S3 相对 B1（MSE） | K6 相对 B1 | K6 相对 Naive K1 | K6 相对 Robust K1 |',
        '|---|---|---|---|---|---|',*acceptance,'',
        '以 MSE 为主验收指标，MAE 同步列出。表内百分数为 MSE 降幅，正数越大越好；方括号为成对循环移动块 bootstrap 的 95% 区间（2000 次，C1 块长 48 个评分起点，C2 块长 2 个，按有效标签点数加权，未做多重比较校正）。区间下界大于 0 才称本次测试流上显著改善；“稳定优于”也采用此标准。',
        f'**冷血验收：S3 在 {s3wins}/6 个单元胜过 B1；K6 全部显著击败 B1：{"是" if all_sig else "否"}；全部稳定优于 Naive：{"是" if all_naive else "否"}；全部优于 Robust K1：{"是" if all_robust else "否"}。**', '',
        f'细分证据：Robust K1 的 MSE 在 {robust_over_naive}/6 个单元低于 Naive K1；K6 在 {cluster_over_robust}/6 个单元低于 Robust K1，其中 {sig_cluster_robust}/6 个单元的成对区间支持显著改善；K6 在 {cluster_over_static}/6 个单元改善自己的静态 S3 基座。', '',
        '这是一轮固定种子可行性证据。块 bootstrap 只描述本次训练下时间片段的不确定性，不能替代多种子重复训练；本轮不足以证明“聚类防遗忘”的一般因果机制。', '',
        '## 实验范围与计时','',
        f'主矩阵真实训练和流式评测耗时 **{seconds/60:.2f} 分钟**，开始 {started.tz_convert("Asia/Shanghai")}，结束 {ended.tz_convert("Asia/Shanghai")}。完整完成 3 数据集 × 2 场景 × 6 模型，共 36 行测试指标；18 次独立基座训练，其余 TTA 共用同单元冻结 S3。',
        f'硬件 {conf["gpu"]}，PyTorch {conf["torch"]}。参数：`{json.dumps(conf["args"],ensure_ascii=False)}`。',
        '保留完整两层 Channel_transformer、4 个时间专家、top-2 原版时间路由；512 宽度。训练上限 20 轮，patience=5，以验证 MAE 选择快照；训练起点步长 4、验证 8、在线推进 4，更新每 8 个推进步，即每 32 个观测时刻。此为限时探测的明确降采样口径，并非 v2 全步长结果的直接横向替代。',
        '切分沿用仓库 TFB 比例：前 80% 为训练验证区间，其中 ETTh1/AQShunyi 用其 75% 训练，Weather 用其 87.5% 训练。标准化仅拟合训练段。全部测试季节覆盖按原始时间顺序保留，不随机打散、不根据未来完整标签筛选窗口。AQ 的真实 NaN 同时保留在观测掩码和评测标签掩码中，打分只计真实存在的标签。', '',
        '六阶梯定义：B0=补零+原版 DUET；B1=因果前填+原版 DUET；S3=软裁剪前填+原版 DUET+双层级一致性；Naive K1=同一 S3+单全局适配器、反馈缺失存储零值/尖峰均参与；Robust K1=同一 S3+单全局适配器、有效反馈过滤；Cluster K6=同一 S3+6 簇 top-3 重叠适配器、相同有效反馈过滤。B0/B1/S3 均在该单元受损训练输入上独立训练，MAE 标签损失加原版时间路由负载均衡损失；离线 Adam 学习率 ETTh1=0.0005，其余=0.001。', '',
        '## 持久流与 C2 的可复现定义','',
        'C1 在整条序列一次性固定 30% 随机缺失和独立 8% 的 ±4 个训练标准差尖峰。不同模型读取完全相同的观测流，不按窗口重采样。',
        'C2 固定 round(0.3N) 个物理通道，每 96 个时刻断连后 48 个；其余通道独立 10% 缺失。在线按 4 步推进，但仅在相对测试边界为 96 整数倍的起点评分，因此每个被评分输入均严格满足这些通道“末尾连续 48 步断连”。随机游走式逐窗重设尾部掩码会让同一历史时刻出现互相矛盾的观测，故采用此持久流定义。C1 与 C2 的评分起点数不同，各场景内 6 模型完全相同。',
        '训练窗口直接来自相同持久损坏机制；C2 的非对齐在线历史也用于反馈。这一周期安排不是现实断连过程的唯一建模方式，应作为探测限制保留。', '',
        '## 因果性、防污染与实现审计','',
        '`test_causality.py` 在 CPU/CUDA 各抽取 3 个起点，未来 values[t:] 替换为 99999 附近随机数并翻转未来 mask；在已有多次在线更新且 t 当下也更新后，96 步预测与全部校准参数逐元素 torch.equal，最大绝对差严格 0.0。另测修复前缀不变、原始水平输入路由器、两层通道注意力、零残差初始化和未激活簇参数不更新。',
        'Online API 只接收 obs[:t]、mask[:t]，无 clean 参数。完整反馈起点 t-144、t-120、t-96；部分反馈起点 t-24，仅监督前 24 步。每段均断言 target_end<=t，采用半开区间，最后可读索引 t-1。测试 clean 仅在全部预测和更新结束后的 scorer 中读取。',
        f'日志共 {int(audit.updates.sum())} 次在线更新，全部目标边界审计通过，全部基座 state_dict 前后逐比特不变，冻结基座 grad 均为空。抗损版有效监督点总计 {int(audit.query("model!=\'TTA_Naive_K1\'").valid_points.sum())}；不使用注入尖峰真值标签筛选，仅凭观测的因果 MAD 检测。',
        'MAD 取当前点之前最多 48 个原始有效观测，预热不足 8 个有效点不裁剪；尺度下界为训练标准化单位 0.05，阈值 3.2×max(1.4826 MAD, 0.05)。保留尖峰指示，先夹紧有效点再前向填补原缺失，首次有效点之前补零。正常陡升仍可能被裁剪，不能把设计意图当作已证明的“不会误伤”。',
        'S3 同一当前骨干 eval 分支充当 stop-grad 教师，融合隐表征和 RevIN 反归一化之前预测同时施加 Huber 一致性，合计权重 0.05。AQ 教师缺失处仅因果前填，标签损失排除 NaN。',
        '描述子拼接各通道均值、标准差、24 采样点差分均值及标准差、通道平均融合特征，整体 L2 归一化。24 为采样点并非所有数据集的 24 小时；Weather 10 分钟采样时对应 4 小时。训练描述子步长 32，K-Means++/n_init=10 固化 K=6 中心，归一化中心用于余弦 top-3、温度 0.15。',
        '每簇 rank=16 残差 + [1,96,N] 偏置，输出层及偏置置零；Adam lr=0.001。抗损更新使用缺失与 MAD 尖峰双掩码、Huber、仅激活簇 L2 锚定 1e-4。对未激活模块不构图且 grad=None，Adam 不会让未激活簇沿旧动量继续更新。',
        '原版 Mahalanobis 通道掩码 eval 也调用 Gumbel 采样；本轮所有模型 eval 使用固定公共 RNG 种子，保留原始掩码操作和两层架构，消除随机采样差异对因果性断言及反馈的干扰。此细节与 v2 随机 eval 不同。', '',
        '## 结果明细与图','',
        '| 数据集 | 场景 | 模型 | MSE | MAE | 评分起点 | 在线更新 |','|---|---|---|---:|---:|---:|---:|']
    for r in metrics.itertuples():
        lines.append(f'| {r.dataset} | {r.scenario} | {r.model} | {r.mse:.6f} | {r.mae:.6f} | {r.scored_origins} | {r.updates} |')
    lines += ['', '![累计误差演化](figures/cumulative_error.png)', '',
              '累计曲线覆盖完整测试时段；它可能掩盖局部波动，逐起点原始误差已保存供独立核验。', '',
              '![昼夜与月份的簇激活](figures/cluster_activation_heatmap.png)', '',
              '热图显示平均软隶属度，包含未评分的在线推进起点。仅显示实际覆盖月份与小时；步长 4 在小时采样的 ETTh1/AQ 上只覆盖每天 6 个固定小时，存在采样混叠，不能外推完整 24 小时细节，也不能把缺失月份或短测试段推断为全年季节规律。各单元独立拟合中心，K0…K5 的编号在不同数据集/场景间没有语义对应关系。', '',
              '## 限制与路线判断','',
              '若上面的全胜验收为否，本轮不能宣称方案一已成立。S3 与 B1 的差异混合了预处理、一致性正则及随机优化，单独保留完整 DUET 路由不足以保证所有场景超越前填。K6 与 K1 的差异才是本轮聚类路由的直接消融；只有跨场景一致且有区间支持的增益才值得进入完整论文实验。',
              '固定 1 个训练种子、降采样起点、固定学习率、周期 C2、短时间自然漂移均限制外推。当前没有刻意构造 A→B→A 的重复工况遗忘测试，没有独立的遗忘度量，因此热图与成绩差异不能直接证明防遗忘机制。',
              '最初 128 宽度/SGD 小探测在主矩阵前中止：其已完成单元和全部残留日志保存在 pilot_sgd，未删除不利结果。发现校准量近乎不变后改用标准 Adam 并扩大骨干；该选择发生在查看部分 ETTh1 测试结果之后，存在探索性选择偏差，不能视为盲测或独立确认。最终报告统一使用一套事先固定的主矩阵配置，不按测试单元挑选最好模型。', '',
              '## 复现','',
              '```powershell',
              '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/test_causality.py',
              '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/run_probe.py --epochs 20 --patience 5 --width 512 --train-stride 4 --val-stride 8 --test-stride 4',
              '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/export_report.py','```',
              '已有 epochs.jsonl 的输出目录会被拒绝，复跑必须使用新的 --output-dir，并把刚运行测试生成的 logs/causality.json 放入对应目录。训练权重仅为本机忽略缓存，不提交；图、CSV、原始训练/审计日志与测试代码提交。v2 文件完全未修改。', '',
              '## 测试时间范围与实际训练记录','',
              '| 数据集 | 场景 | 第一起点 | 最后起点 | 推进起点数 |','|---|---|---|---|---:|']
    for (dataset,scenario),group in acts.groupby(['dataset','scenario'],sort=False):
        lines.append(f'| {dataset} | {scenario} | {group.date.iloc[0]} | {group.date.iloc[-1]} | {len(group)} |')
    lines += ['', '| 数据集 | 场景 | 模型 | 实际轮数 | 入选轮次 | 训练窗口 | 验证窗口 |','|---|---|---|---:|---:|---:|---:|']
    for r in training_summary.itertuples():
        lines.append(f'| {r.dataset} | {r.scenario} | {r.model} | {r.trained_epochs} | {r.selected_epoch} | {r.train_windows} | {r.validation_windows} |')
    lines += ['', '附加审计：`logs/trained_causality.json` 对 6 个真实数据单元的已训练 S3 再执行未来篡改测试；`verify_run.py` 还从逐起点原始误差独立重聚合核对全部 36 行 MSE/MAE。', '',
              'C2 的验证阶段按统一验证步长使用全部相位，测试只在断连尾部对齐相位打分，存在验证/测试断连相位构成差异；六种方法共用该规则，但这仍会影响早停快照是否最适合断连尾部。下一轮应提前固定与测试一致的验证相位规则，不能在本轮看过成绩后修改并择优汇报。']
    (OUT/'方案一_可行性探测报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(f'Exported 36 metrics, {len(curves)} error rows; main runtime={seconds:.1f}s')

if __name__=='__main__': main()
