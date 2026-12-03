"""Only report locked V3 results, with V2-equivalent paired block bootstrap."""
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from export_v2 import bootstrap

BASE=Path(__file__).resolve().parent;OUT=BASE/'runs_v3'
DATASETS=['ETTh1','Weather','AQShunyi']
PAIRS=[('S3_Base','B1'),('TTA_Cluster_Full','B1'),('TTA_Cluster_Full','S3_Base'),
       ('TTA_Cluster_Full','TTA_Naive_K1'),('TTA_Cluster_Full','TTA_Robust_K1')]
LABELS={'S3_Base':'Static S3','TTA_Naive_K1':'Naive K1','TTA_Robust_K1':'Robust K1','TTA_Cluster_Full':'Hierarchical K6'}

def main():
    metrics=pd.read_csv(OUT/'tables'/'metrics.csv');curves=pd.read_csv(OUT/'tables'/'rolling_errors.csv')
    acts=pd.read_csv(OUT/'tables'/'activations.csv');selected=pd.read_csv(OUT/'tables'/'selected_hyperparameters.csv')
    conf=json.loads((OUT/'logs'/'run_config.json').read_text())
    lock=json.loads((OUT/'logs'/'selection_lock.json').read_text())
    identity=[json.loads(r) for r in (OUT/'logs'/'baseline_identity.jsonl').read_text().splitlines()]
    audit=[json.loads(r) for r in (OUT/'logs'/'test_audit.jsonl').read_text().splitlines()]
    assert len(metrics)==36 and len(selected)==18 and len(identity)==18
    assert all(r['exact_csv_string_match'] for r in identity)
    assert all(r['test_runs']==1 and r['max_target_end_minus_t']<=0 for r in audit)
    assert conf['all_18_weights_unchanged']
    assert not metrics.duplicated(['dataset','scenario','model']).any()
    # Independently regenerate every metric from raw per-origin error sums.
    for r in metrics.itertuples():
        trace=curves.query('dataset==@r.dataset and scenario==@r.scenario and model==@r.model')
        assert len(trace)==r.scored_origins
        assert np.isclose(r.mse,trace.squared_error.sum()/trace['count'].sum(),rtol=1e-12)
        assert np.isclose(r.mae,trace.absolute_error.sum()/trace['count'].sum(),rtol=1e-12)
    comparisons=[];table=[]
    for dataset in DATASETS:
        for scenario in ['C1','C2']:
            cell=metrics.query('dataset==@dataset and scenario==@scenario').set_index('model')
            trace=curves.query('dataset==@dataset and scenario==@scenario')
            p=trace.pivot(index='origin',columns='model',values='window_mse')
            weights=trace.pivot(index='origin',columns='model',values='count')
            assert not p.isna().any().any() and weights.eq(weights.iloc[:,0],axis=0).all().all()
            fields=[]
            for candidate,ref in PAIRS:
                gain=100*(cell.loc[ref,'mse']-cell.loc[candidate,'mse'])/cell.loc[ref,'mse']
                low,high=bootstrap(p[ref].to_numpy(),p[candidate].to_numpy(),weights.iloc[:,0].to_numpy())
                comparisons.append(dict(dataset=dataset,scenario=scenario,candidate=candidate,reference=ref,
                    mse_improvement_pct=gain,ci95_low=low,ci95_high=high,significant_better=low>0,
                    block_origins=96,block_raw_steps=192,replicates=2000))
                fields.append(f'{gain:+.2f}% [{low:+.2f}, {high:+.2f}]')
            table.append(f'| {dataset} | {scenario} | '+' | '.join(fields)+' |')
    comparisons=pd.DataFrame(comparisons);comparisons.to_csv(OUT/'tables'/'paired_bootstrap.csv',index=False)
    plt.rcParams.update({'font.size':9,'axes.grid':True,'grid.alpha':.2})
    fig,axes=plt.subplots(3,2,figsize=(13,10),constrained_layout=True)
    for i,dataset in enumerate(DATASETS):
        for j,scenario in enumerate(['C1','C2']):
            ax=axes[i,j]
            for model,label in LABELS.items():
                trace=curves.query('dataset==@dataset and scenario==@scenario and model==@model')
                ax.plot(pd.to_datetime(trace.date),trace.cumulative_mse,label=label,lw=1.3)
            ax.set_title(f'{dataset} / {scenario}');ax.set_ylabel('Cumulative normalized MSE')
            ax.tick_params(axis='x',rotation=25)
    axes[0,0].legend(fontsize=8)
    fig.savefig(OUT/'figures'/'cumulative_error.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(6,2,figsize=(15,15),constrained_layout=True);heat=[]
    for row,(dataset,scenario) in enumerate((d,s) for d in DATASETS for s in ['C1','C2']):
        group=acts.query('dataset==@dataset and scenario==@scenario')
        for col,field in enumerate(['hour','month']):
            matrix=group.groupby(field)[[f'cluster_{k}' for k in range(6)]].mean().T
            ax=axes[row,col];im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=1,cmap='magma')
            ax.set_xticks(range(len(matrix.columns)),matrix.columns)
            ax.set_yticks(range(6),[f'K{k}' for k in range(6)])
            ax.set_title(f'{dataset} / {scenario}: mean weight by {field}');ax.grid(False)
            for key,series in matrix.items():
                for k,v in enumerate(series):heat.append(dict(dataset=dataset,scenario=scenario,group=field,bin=key,cluster=k,mean_weight=v))
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Mean membership weight',shrink=.5)
    fig.savefig(OUT/'figures'/'cluster_activation_heatmap.png',dpi=180);plt.close(fig)
    pd.DataFrame(heat).to_csv(OUT/'tables'/'heatmap_source.csv',index=False)
    started=pd.Timestamp(conf['started_utc']);ended=pd.Timestamp(conf['completed_utc'])
    lines=['# 方案一 v3 最终验证报告','',
        '| 数据集 | 场景 | S3 vs B1 | K6 vs B1 | K6 vs S3 | K6 vs Naive K1 | K6 vs Robust K1 |',
        '|---|---|---|---|---|---|---|',*table,'',
        '正数为标准化MSE降幅；方括号为成对循环移动块Bootstrap 95%区间。完全沿用v2口径：2000次，96个评分起点/192原始步一块，按有效真实标签数加权，下界>0才记显著胜出；未校正多重比较。','',
        '| 对比 | C1 数值胜出/显著胜出 | C2 数值胜出/显著胜出 | 全部数值胜出/显著胜出 |','|---|---|---|---|']
    for candidate,ref in PAIRS:
        group=comparisons.query('candidate==@candidate and reference==@ref');counts=[]
        for scenario in ['C1','C2',None]:
            sub=group if scenario is None else group.query('scenario==@scenario')
            counts.append(f'{int((sub.mse_improvement_pct>0).sum())}/{len(sub)}；{int(sub.significant_better.sum())}/{len(sub)}')
        lines.append(f'| {candidate} vs {ref} | '+' | '.join(counts)+' |')
    full=comparisons.query("candidate=='TTA_Cluster_Full'")
    versus_static=full.query("reference=='S3_Base'")
    versus_global=full.query("reference=='TTA_Robust_K1'")
    lines+=['',f'**K6所有场景及全部四个对照均显著胜出的验收：{"通过" if full.significant_better.all() else "未通过"}。**', '',
        f'核心机制验收：K6相对自己的静态S3在{int((versus_static.mse_improvement_pct>0).sum())}/6单元数值胜出、{int(versus_static.significant_better.sum())}/6显著胜出；相对共享全局Robust K1在{int((versus_global.mse_improvement_pct>0).sum())}/6单元数值胜出、{int(versus_global.significant_better.sum())}/6显著胜出。只在超越静态基座后，在线收益才成立；只有进一步稳定超越全局校准，才支持新增簇分支的必要性。', '',
        '这是在既有数据与已选v2基座上的验证流选参试验。v2骨干曾用同一验证段早停，原型来自训练段；本轮新校准器的超参选择没有使用测试标签，但不能把本轮视为独立数据上的完全盲测确认，也不能把统计相关的单次训练成绩外推为已证明的防遗忘机制。','',
        '## 权重与运行审计','',
        f'直接读取18个v2缓存权重，无基座训练、删除、覆盖或重存操作；运行前后全部SHA256一致。18行B0/B1/S3的MSE和MAE通过独立重算，与v2 CSV原始十进制字符串逐字相同。完整36行指标可由逐起点误差重聚合核验。',
        f'运行开始 {started.tz_convert("Asia/Shanghai")}，结束 {ended.tz_convert("Asia/Shanghai")}，主运行墙钟 {(ended-started).total_seconds()/60:.2f} 分钟；设备 {conf["gpu"]}。耗时包含六单元全部验证网格、单样本骨干前向重验及一次锁定测试。','',
        '## 校准器与无泄漏协议','',
        '基函数从常数、线性t/96、周期cos/sin四列进行QR正交化后按行单位范数固定为[4,96]。QR后的后三行是原始函数张成空间内的正交组合；并非四个原始函数天然互相正交。校准器为offset[1,1,N]、scale_delta[1,1,N]、Linear(512,4)、GELU、零初始化Linear(4,4,bias=False)乘固定基。offset和scale_delta零初始化。x_mean为输入修复序列在原有效掩码位置的均值；缩放项为scale_delta×(y_base-x_mean)。',
        '独立96步偏置已消除；基函数波形平滑，但scale_delta乘原始y_base会保留基座自身的步间变化，不能声称整个残差必然低频或有严格导数界。',
        'Robust K1与Naive K1只有一个global模块；K6有相同global加6个簇模块。训练段固化原型沿用v2，路由恢复余弦top-3/0.15，所有样本更新global，只有回放批激活簇更新。未激活模块不构图、grad=None，Adam旧动量不会改动其参数。',
        '锚定采用相对各参数初始化值的平方L2位移（down随机投影的初始值不被强迫收缩到零）；global系数anchor，簇分支3×anchor。每24原始时刻单步Adam，回放t-96-24i(i=0..5)六个成熟窗口及t-24前24步；损失0.5 MSE+0.5 Huber。Naive使用所有已揭晓反馈含缺失存储0，Robust/K6按原缺失掩码与v2双判据检测过滤。',
        '严格因果API只接受obs[:t]、mask[:t]。反馈目标半开区间终止<=t，最后可读t-1。缓存历史每个条目从自己的obs[:s]编码；即使评估前预提取，也不含该预测起点之后的数据。基座eval固定与v2相同公共RNG，所有编码保持单样本前向以保留随机通道掩码语义。校准参数不变的24步区间批量预测12个起点，仅合并无状态计算。',
        '先完成全部六单元验证选择，写入不可变selection_lock.json，再进入任何测试前向/评分；每种方法和单元独立选最小验证流MSE，测试从val_end重新零初始化校准器。验证标签仅给评分器，在线损失始终使用受损观测反馈。数据文件为重建与v2相同持久损坏机制会被解码，验证阶段传给特征提取/选参的值数组均裁到val_end，测试值不参与选择。',
        f'锁定时间 {lock["locked_utc"]}，锁定前测试评估次数={lock["test_evaluations_before_lock"]}。10档网格=9个指定学习率/锚定组合+lr=0静态保护档；选参后测试每单元/方法只运行一次，未根据测试结果重新选择。',
        '强制门禁覆盖CPU/CUDA未来99999篡改后参数与96步预测字节相同、绝对误差0.0、初始输出等于基座、正交基、未激活簇已有动量仍参数不变。主运行中所有未激活簇更新均含grad=None与参数相等断言，所有反馈段边界断言通过。另对六个真实缓存骨干执行不评分、不选参的未来篡改复验，也全部通过0.0误差。','',
        '## 真实参数量','', '| 通道数 | v2单模块 | v3单模块 | 压缩比例 |','|---:|---:|---:|---:|']
    for n,counts in conf['parameter_counts'].items():
        lines.append(f'| {n} | {counts["v2"]} | {counts["v3"]} | {1-counts["v3"]/counts["v2"]:.2%} |')
    lines+=['', '指定Linear(512,4)本身就有2052个参数，因此本实现忠实使用指定结构，不能声称95%以上压缩。K6全模型拥有7个v3模块，表中是单模块比较。','',
        '## 验证流选择明细','', '| 数据集 | 场景 | 方法 | lr | anchor_global | 验证MSE | 验证MAE |','|---|---|---|---:|---:|---:|---:|']
    for r in selected.itertuples():lines.append(f'| {r.dataset} | {r.scenario} | {r.model} | {r.lr:g} | {r.anchor_global:g} | {r.mse:.6f} | {r.mae:.6f} |')
    lines+=['', '全部180个候选真实成绩见validation_grid.csv，lr=0被选择时测试输出严格保持基座；这意味着验证流没有支持该单元进行非零更新，不能把零更新称为在线适应成功。最优配置若位于学习率网格上边界，本轮仍保持预定网格，不扩大搜索并用已见测试结果择优。','',
        '## 测试36行指标','', '| 数据集 | 场景 | 方法 | MSE | MAE | 起点数 | 更新步数 |','|---|---|---|---:|---:|---:|---:|']
    for r in metrics.itertuples():lines.append(f'| {r.dataset} | {r.scenario} | {r.model} | {r.mse:.8f} | {r.mae:.8f} | {r.scored_origins} | {r.updates} |')
    lines+=['', '![累计误差](runs_v3/figures/cumulative_error.png)','',
        '![簇激活](runs_v3/figures/cluster_activation_heatmap.png)','',
        '热图为路由平均软隶属度。即使lr=0路由也可变化，但这并不代表参数发生更新。中心编号不跨数据单元对齐；小时数据步长2仅覆盖每天12个固定小时，月份也仅限测试段实际范围。','',
        '## 复现与限制','',
        '```powershell',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/test_v3_causality.py',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/run_v3_cached_tta.py',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/verify_v3.py',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/export_v3.py','```','',
        '必须保留本机runs_v2/cache的18个权重，权重不上传Git。runs_v3已有run_config时拒绝重新运行以免覆盖一次性测试记录；独立复现应使用隔离checkout和新的输出目录。runs_v2内容未修改。',
        '本轮同时改变参数化、层次结构、路由和更新策略，无法单独认定哪个改动导致差异。沿用v2双判据过滤器仍可能误判真实高峰或漏检尖峰，AQShunyi C1的Naive胜出必须保留，不能宣称防污染普遍成立。独立基座训练种子只有一个；验证段短且自然漂移与测试段可能不同，选参泛化失败也是有效结果。未做A→B→A专项遗忘度量，未使用独立新数据或多种子确认。']
    (BASE/'方案一_v3最终验证报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Exported V3: 36 metrics, exact baseline identities, paired CIs and two figures')

if __name__=='__main__':main()
