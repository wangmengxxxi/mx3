"""V2 report and figures derived only from the completed uniform-origin stream."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
OUT=BASE/'runs_v2'
DATASETS=['ETTh1','Weather','AQShunyi']
MODELS=['B0','B1','S3_Base','TTA_Naive_K1','TTA_Robust_K1','TTA_Cluster_Full']
LABELS=dict(zip(MODELS[2:],['Static S3','Naive K1','Robust K1','Cluster K6']))

def jsonl(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]

def bootstrap(ref,full,weights,block=96):
    rng=np.random.default_rng(2021); n=len(ref); out=[]
    for _ in range(2000):
        starts=rng.integers(0,n,int(np.ceil(n/block)))
        ids=((starts[:,None]+np.arange(block))%n).ravel()[:n]
        r=(ref[ids]*weights[ids]).sum(); f=(full[ids]*weights[ids]).sum()
        out.append(100*(r-f)/r)
    return np.percentile(out,[2.5,97.5])

def main():
    metrics=pd.read_csv(OUT/'tables'/'metrics.csv')
    curves=pd.read_csv(OUT/'tables'/'rolling_errors.csv')
    acts=pd.read_csv(OUT/'tables'/'activations.csv')
    epochs=pd.DataFrame(jsonl(OUT/'logs'/'epochs.jsonl'))
    audit=pd.DataFrame(jsonl(OUT/'logs'/'audit.jsonl'))
    data=pd.DataFrame(jsonl(OUT/'logs'/'data.jsonl'))
    observed_stats=pd.read_csv(OUT/'tables'/'verified_data_stats.csv')
    conf=json.loads((OUT/'logs'/'run_config.json').read_text())
    gate=json.loads((OUT/'logs'/'causality.json').read_text())
    trained=json.loads((OUT/'logs'/'trained_causality.json').read_text())
    assert gate['passed'] and trained['passed']
    assert len(metrics)==36 and not metrics.duplicated(['dataset','scenario','model']).any()
    assert audit.backbone_bitwise_unchanged.all() and not audit.backbone_has_grad.any()
    assert (audit.max_target_end_minus_t<=0).all()
    assert (metrics.scored_origins==metrics.stream_origins).all()
    assert (audit.updates==2*audit.update_events).all()
    assert (audit.feedback_samples==10*audit.update_events).all()
    assert (audit.partial_samples==2*audit.update_events).all()
    comparisons=[];acceptance=[]
    pairs=[('S3_Base','B1'),('TTA_Cluster_Full','B1'),
           ('TTA_Cluster_Full','TTA_Naive_K1'),('TTA_Cluster_Full','TTA_Robust_K1'),
           ('TTA_Cluster_Full','S3_Base'),('TTA_Robust_K1','TTA_Naive_K1')]
    for dataset in DATASETS:
        for scenario in ['C1','C2']:
            cell=metrics.query('dataset==@dataset and scenario==@scenario').set_index('model')
            trace=curves.query('dataset==@dataset and scenario==@scenario')
            pivot=trace.pivot(index='origin',columns='model',values='window_mse')
            weights=trace.pivot(index='origin',columns='model',values='count')
            assert not pivot.isna().any().any()
            assert (weights.eq(weights.iloc[:,0],axis=0)).all().all()
            values=[]
            for candidate,ref in pairs:
                improve=100*(cell.loc[ref,'mse']-cell.loc[candidate,'mse'])/cell.loc[ref,'mse']
                low,high=bootstrap(pivot[ref].to_numpy(),pivot[candidate].to_numpy(),weights.iloc[:,0].to_numpy())
                comparisons.append(dict(dataset=dataset,scenario=scenario,candidate=candidate,reference=ref,
                    mse_improvement_pct=improve,ci95_low=low,ci95_high=high,significant_better=low>0,
                    bootstrap_replicates=2000,block_origins=96,block_raw_steps=192))
                values.append(f'{improve:+.2f}% [{low:+.2f}, {high:+.2f}]')
            acceptance.append(f'| {dataset} | {scenario} | '+' | '.join(values[:4])+' |')
    comparisons=pd.DataFrame(comparisons)
    comparisons.to_csv(OUT/'tables'/'paired_bootstrap.csv',index=False)
    all_success=all(comparisons.query('candidate==@candidate and reference==@ref').significant_better.all()
                    for candidate,ref in pairs[:4])
    epochs.to_csv(OUT/'tables'/'epochs.csv',index=False)
    summary=epochs.groupby(['dataset','scenario','model']).agg(trained_epochs=('epoch','max'),
        selected_epoch=('best_epoch','last'),train_windows=('train_windows','first'),
        validation_windows=('validation_windows','first'),seconds=('seconds','sum')).reset_index()
    assert len(summary)==18
    summary.to_csv(OUT/'tables'/'training_summary.csv',index=False)
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2})
    fig,axes=plt.subplots(3,2,figsize=(13,10),constrained_layout=True)
    for i,dataset in enumerate(DATASETS):
        for j,scenario in enumerate(['C1','C2']):
            ax=axes[i,j]
            for model,label in LABELS.items():
                trace=curves.query('dataset==@dataset and scenario==@scenario and model==@model')
                ax.plot(pd.to_datetime(trace.date),trace.cumulative_mse,label=label,lw=1.2)
            ax.set_title(dataset+' / '+scenario);ax.set_ylabel('Cumulative normalized MSE')
            ax.tick_params(axis='x',rotation=25)
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT/'figures'/'cumulative_error.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(6,2,figsize=(15,15),constrained_layout=True); heat=[]
    for row,(dataset,scenario) in enumerate((d,s) for d in DATASETS for s in ['C1','C2']):
        subset=acts.query('dataset==@dataset and scenario==@scenario')
        for col,group in enumerate(['hour','month']):
            matrix=subset.groupby(group)[[f'cluster_{k}' for k in range(6)]].mean().T
            ax=axes[row,col];im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=1,cmap='magma')
            ax.set_xticks(range(len(matrix.columns)),matrix.columns)
            ax.set_yticks(range(6),[f'K{k}' for k in range(6)])
            ax.set_title(f'{dataset} / {scenario}: mean weight by {group}');ax.grid(False)
            for key,series in matrix.items():
                for k,v in enumerate(series):heat.append(dict(dataset=dataset,scenario=scenario,group=group,bin=key,cluster=k,mean_weight=v))
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Mean membership weight',shrink=.5)
    fig.savefig(OUT/'figures'/'cluster_activation_heatmap.png',dpi=180);plt.close(fig)
    pd.DataFrame(heat).to_csv(OUT/'tables'/'heatmap_source.csv',index=False)
    started=pd.Timestamp(conf['started_utc']);ended=pd.Timestamp(conf['completed_utc'])
    lines=['# 方案一 v2 精修验证报告','',
        '| 数据集 | 场景 | S3 相对 B1 | K6 相对 B1 | K6 相对 Naive K1 | K6 相对 Robust K1 |',
        '|---|---|---|---|---|---|',*acceptance,'',
        '主指标为标准化 MSE；正数为候选相对对照的 MSE 降幅。方括号为成对循环移动块 Bootstrap 95% 区间，2000 次重采样，块长 96 个起点（192 原始步），按真实有效标签点数加权；下界>0 记显著胜出。与首轮使用同类方法；由于步长改为 2，统一保留 192 步时间块，不能沿用首轮 C2 的稀疏评分块数。未做多重比较校正。','',
        f'**全场景显著胜出的严格验收：{"通过" if all_success else "未通过"}。** 下表将静态修复收益、在线校准收益和分簇增益分开计数，不以预期方向替代实际成绩。','',
        '| 对比 | C1 数值胜率 / 显著胜率 | C2 数值胜率 / 显著胜率 | 全部数值胜率 / 显著胜率 |',
        '|---|---|---|---|']
    for candidate,ref in pairs:
        part=comparisons.query('candidate==@candidate and reference==@ref');counts=[]
        for scenario in ['C1','C2',None]:
            group=part if scenario is None else part.query('scenario==@scenario')
            counts.append(f'{int((group.mse_improvement_pct>0).sum())}/{len(group)} / {int(group.significant_better.sum())}/{len(group)}')
        lines.append(f'| {candidate} vs {ref} | '+' | '.join(counts)+' |')
    s3=comparisons.query("candidate=='S3_Base' and reference=='B1'")
    isolation=comparisons.query("candidate=='TTA_Cluster_Full' and reference=='TTA_Robust_K1'")
    ownbase=comparisons.query("candidate=='TTA_Cluster_Full' and reference=='S3_Base'")
    lines+=['',
        f'**本轮判断：静态 S3 在 {int((s3.mse_improvement_pct>0).sum())}/6 单元数值超越 B1，其中 {int(s3.significant_better.sum())}/6 显著；K6 在 {int((isolation.mse_improvement_pct>0).sum())}/6 超越 Robust K1，且在 {int((isolation.ci95_high<0).sum())}/6 单元显著更差。K6 在 {int((ownbase.mse_improvement_pct<0).sum())}/6 单元劣于自己的静态基座。当前应保留静态鲁棒基座的正面证据，否定“加密回放+锐化路由必然改善分簇校准”的预期。**', '',
        '本轮三项联动改动不能单独确认在线退化的根因；更新强度、回放构成和路由锐度需要分别消融后才能区分。单种子与同一数据集上的方案迭代属于探索性验证；Bootstrap 只反映给定训练权重下的时间片段不确定性，不能替代多种子训练或独立数据确认，也不能单凭 K6 的优势证明防遗忘机制。','',
        '## 运行与首轮追溯','',
        f'完整矩阵 3×2×6=36 行，18 次独立基座训练；主运行耗时 {(ended-started).total_seconds()/60:.2f} 分钟。开始 {started.tz_convert("Asia/Shanghai")}，结束 {ended.tz_convert("Asia/Shanghai")}。设备 {conf["gpu"]}，PyTorch {conf["torch"]}。',
        f'真实运行参数：`{json.dumps(conf["args"],ensure_ascii=False)}`。所有基座宽度 512、完整 2 层通道注意力、原版 RevIN 前路由、4 时间专家/top-2；epochs 上限 20、patience 5，验证 MAE 选择快照。离线 Adam 学习率 ETTh1=0.0005，其余=0.001；训练损失为 MAE + 原版路由平衡损失，S3 另加权重 0.05 的融合特征及反归一化前预测 Huber 一致性，干净教师 stop-grad。',
        '首轮提交 `54dc6ca` 的 tables/logs/figures/中文报告均原样保留，五个可执行脚本字节快照另存 source_v1。新产出全部位于 runs_v2；新代码保留原脚本入口，source_v1 是归档快照，独立复跑请 checkout 首轮提交。首轮与本轮 C2 损坏定义、评分密度不同，不能把跨轮 MSE 差直接归因于 repair 改动。','',
        '## 三项精修与审计','',
        '1. 双判据修复：窗口内每个时刻仅看更早的最多 48 个有效观测；长期中位数/MAD 和最近 3 个有效观测中位数同时使用。mad_diff 明确定义为最近有效相邻观测绝对一阶差分的中位数，不是差分围绕自身中位数的 MAD；尺度分别 max(1.4826 MAD,0.05) 与 max(1.4826 mad_diff,0.05)×sqrt(min(gap,9))。至少 8 个历史有效点预热；超过 3.5 倍长期尺度且超过 3.8 倍近期步差尺度才触发；仅触发点夹紧到近期中心±3 倍步差尺度。其余有效值逐比特原样保留，最后因果前填缺失，首次观测前补零。',
        '规定测试在 CPU/CUDA 上验证完整观测 0→4 斜坡与幅值 4 正弦峰零误报、正负单/双点 ±4 毛刺全部捕获并压到绝对值≤0.150001、未来值 99999 与未来掩码篡改后参数及 96 步预测差严格 0。还验证缺失存储值无影响、未激活簇即使曾有 Adam 动量也 grad=None 且参数不变。',
        '**未隐藏的反例**：额外压力测试“幅值4的96点正弦，每7点缺失一次”在下降尾部第86点出现1个误报；初次失败日志为 runs_v2/logs/initial_stress_test_failure.log。规定的无缺失斜坡/正弦及额外缺失斜坡断言通过，但不能据此声称所有带缺失真实高峰零误伤。本轮没有使用尖峰注入真值或 clean 测试标签来决定修复/过滤。',
        '2. C2 持久随机断连：每通道独立交替连接与断连。连接持续时间服从均值192的几何分布，断连长度均匀24..72，构成半马尔可夫过程，长期期望块缺失率48/(192+48)=20%；序列边界的初始截断块残余长度1..72，尾端块也可能截断。再叠加独立5%丢包及2% ±4σ尖峰，保留AQ真实NaN。C1维持30%随机缺失+8%尖峰。整条流一次生成，历史观测不因窗口改变。',
        '训练、验证、测试在各自合法起点区间统一步长2，不按断连相位筛选；测试全部推进起点参与评分。切分比例与首轮相同，标准化仅拟合训练段。AQ 不筛除目标含NaN的整个窗口，评分逐点排除无真实标签位置。',
        '3. K6 余弦 top-2 / 温度0.07。每16个原始时刻（相对测试边界）更新，8个完整反馈起点 t-96-16i (i=0..7)，加 t-32、t-16 的前32/16步局部反馈；每事件2步 Adam lr=0.001，Huber+激活簇L2锚定1e-4。各样本恰好2簇激活；10样本回放批的激活簇并集可能超过2，只有整个回放批均未激活的簇保证grad=None、不受动量覆盖。',
        '三种TTA共用同单元冻结S3和同一因果反馈包（基座预测/融合特征仅来自观测历史）；Naive直接监督已揭晓含零/尖峰流，Robust与K6仅监督非缺失、未被双判据检测为尖峰点。完整段最后索引≤t-1，部分段严格截断到t；Online不接收clean，clean测试标签仅在所有更新/预测后评分。原版eval通道掩码固定公共RNG状态以消除Gumbel采样对因果对比的干扰，原操作及架构保留。',
        f'门禁 {gate["tests"]} 项通过；六个真实已训练单元追加未来篡改复验通过；冻结基座权重全部逐比特不变且grad为空；{int(audit.update_events.sum())}个更新事件、{int(audit.updates.sum())}个Adam步，全部目标边界断言通过。36行指标从逐起点误差独立重聚合核验通过。','',
        '## 持久流实测损坏统计','',
        '| 数据集 | 场景 | 块缺失率 | 训练/验证/测试块缺失率 | 总观测缺失率 |','|---|---|---:|---|---:|']
    for r in data.itertuples():
        c=r.corruption
        verified=observed_stats.query('dataset==@r.dataset and scenario==@r.scenario').iloc[0]
        assert verified.source_sha256==r.source_sha256
        lines.append(f'| {r.dataset} | {r.scenario} | {c.get("block_missing_rate",0):.3%} | {c.get("split_block_rates",{})} | {verified.observed_missing_rate:.3%} |')
    lines+=['', '| 数据集 | 场景 | 第一起点 | 最后起点 | 评分/推进起点数 |','|---|---|---|---|---:|']
    for (dataset,scenario),group in acts.groupby(['dataset','scenario'],sort=False):
        cell=metrics.query('dataset==@dataset and scenario==@scenario')
        assert (cell.scored_origins==len(group)).all()
        lines.append(f'| {dataset} | {scenario} | {group.date.iloc[0]} | {group.date.iloc[-1]} | {len(group)}/{len(group)} |')
    lines+=['', '## 路由实际隔离度','',
        'Top-2 限制了激活支持集，但不能直接保证单簇权重占主导。下表从真实隶属度计算，熵单位为nat，双簇等权时熵为ln(2)≈0.693。', '',
        '| 数据集 | 场景 | 平均最大隶属权重 | 平均路由熵 |','|---|---|---:|---:|']
    route_stats=[]
    for (dataset,scenario),group in acts.groupby(['dataset','scenario'],sort=False):
        u=group[[f'cluster_{k}' for k in range(6)]].to_numpy()
        assert ((u>0).sum(1)==2).all()
        assert np.allclose(u.sum(1),1)
        max_weight=float(u.max(1).mean())
        entropy=float(-(u*np.log(np.clip(u,1e-12,1))).sum(1).mean())
        route_stats.append(dict(dataset=dataset,scenario=scenario,mean_max_weight=max_weight,mean_entropy=entropy))
        lines.append(f'| {dataset} | {scenario} | {max_weight:.4f} | {entropy:.4f} |')
    pd.DataFrame(route_stats).to_csv(OUT/'tables'/'routing_summary.csv',index=False)
    lines+=['', '## 修复检测的独立离线审计','',
        '在完全相同的v2观测窗口上比较首轮与双判据检测，仅统计每个测试历史窗口最后一点，避免重叠窗口重复计数。注入标签通过固定生成种子复建，并核对观测与clean差值；只用于本节诊断，从不传给训练、修复或Online。未注入点可能包含数据本身的真实传感异常，故这里的误报率严格指“相对合成注入标签的非注入点触发率”，不是人工标注的真实正常点误判率。', '',
        '| 数据集 | 场景 | 检测器 | 注入尖峰召回率 | 非注入点触发率 | 注入检测精确率 |','|---|---|---|---:|---:|---:|']
    diagnostics=pd.read_csv(OUT/'tables'/'repair_diagnostics.csv')
    for r in diagnostics.itertuples():
        lines.append(f'| {r.dataset} | {r.scenario} | {r.repair} | {r.injected_recall:.2%} | {r.noninjected_false_positive_rate:.2%} | {r.precision:.2%} |')
    lines+=['', '诊断降低误触发与预测MSE改善是不同证据，不能由前者保证后者。诊断在主运行期间另进程执行，主运行墙钟时间包含其共享GPU带来的开销。','',
        '## 真实指标','', '| 数据集 | 场景 | 模型 | MSE | MAE | 评分起点 | 更新事件/Adam步 |','|---|---|---|---:|---:|---:|---:|']
    for r in metrics.itertuples():
        lines.append(f'| {r.dataset} | {r.scenario} | {r.model} | {r.mse:.6f} | {r.mae:.6f} | {r.scored_origins} | {r.update_events}/{r.updates} |')
    lines+=['', '![累计误差](runs_v2/figures/cumulative_error.png)','',
            '![簇激活](runs_v2/figures/cluster_activation_heatmap.png)','',
            '热图为实际覆盖小时/月的平均隶属度，各单元中心编号没有跨单元语义对齐。小时数据步长2仅覆盖12个小时，存在时间采样混叠；Weather测试仅覆盖部分季节，不能外推全年。描述子仍采用24采样点差分（Weather为4小时），其余原型拟合规则沿用首轮训练段K-Means++/n_init=10。','',
            '## 实际训练与复现','',
            '| 数据集 | 场景 | 模型 | 轮数 | 入选轮次 | 训练/验证窗口 |','|---|---|---|---:|---:|---:|']
    for r in summary.itertuples():
        lines.append(f'| {r.dataset} | {r.scenario} | {r.model} | {r.trained_epochs} | {r.selected_epoch} | {r.train_windows}/{r.validation_windows} |')
    lines+=['', '```powershell',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/test_causality.py',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/run_probe.py --width 512 --epochs 20 --patience 5 --train-stride 2 --val-stride 2 --test-stride 2',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/verify_run.py',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/export_v2.py','```','',
        '复跑必须新输出目录并提供刚运行门禁的causality.json，已有epochs.jsonl会被拒绝。当前报告与图读取runs_v2；权重仅在本地cache缓存且不提交。修复、C2协议和在线更新三项同时改变，本轮不隔离各改动的独立贡献。尚未做多种子或A→B→A专项遗忘检验。']
    (BASE/'方案一_v2精修验证报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Exported V2:',len(metrics),'metrics;',len(curves),'rolling rows;', (ended-started).total_seconds(),'seconds')

if __name__=='__main__':main()
