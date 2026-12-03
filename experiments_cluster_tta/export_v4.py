"""Natural-season V4 adjudication; every number derives from scored stream logs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from run_v4_drift import OUT,BASE,SPLITS,CELLS,sha

MODELS=['B0','B1','S3_Base','TTA_Naive_K1','TTA_Robust_K1','TTA_Cluster_Full']
PAIRS=[('TTA_Cluster_Full',r) for r in ['B1','S3_Base','TTA_Naive_K1','TTA_Robust_K1']]
LABELS={'S3_Base':'Static S3','TTA_Naive_K1':'Naive K1','TTA_Robust_K1':'Robust K1','TTA_Cluster_Full':'Dynamic cluster K6'}

def jsonl(path):return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]

def phase_mask(dataset,dates,phase):
    month=dates.dt.month
    if phase=='Full':return np.ones(len(dates),dtype=bool)
    if phase=='Phase-B':
        months=[6,7,8] if dataset=='Weather' else ([11,12,1,2] if dataset=='AQShunyi' else [12,1,2])
    else:
        months=[10,11] if dataset=='Weather' else ([4,5,6,7,8] if dataset=='AQShunyi' else [6,7,8,9])
    # Only already-held-out test origins are passed. Return month ranges occur in next year for hourly sets.
    return month.isin(months).to_numpy()

def bootstrap(ref,candidate,count,block):
    rng=np.random.default_rng(2021);n=len(ref);gains=[]
    for _ in range(2000):
        starts=rng.integers(0,n,int(np.ceil(n/block)))
        ids=((starts[:,None]+np.arange(block))%n).ravel()[:n]
        a=(ref[ids]*count[ids]).sum();b=(candidate[ids]*count[ids]).sum()
        gains.append(100*(a-b)/a)
    return np.percentile(gains,[2.5,97.5])

def main():
    conf=json.loads((OUT/'logs'/'run_config.json').read_text())
    gate=json.loads((OUT/'logs'/'causality.json').read_text())
    trained=json.loads((OUT/'logs'/'trained_causality.json').read_text())
    lock=json.loads((OUT/'logs'/'selection_lock.json').read_text())
    policy=json.loads((OUT/'logs'/'adjudication_policy.json').read_text(encoding='utf-8'))
    assert gate['passed'] and trained['passed'] and lock['test_runs_before_lock']==0
    assert pd.Timestamp(policy['written_utc'])<pd.Timestamp(lock['locked_utc'])
    metrics=pd.read_csv(OUT/'tables'/'metrics.csv');curves=pd.read_csv(OUT/'tables'/'rolling_errors.csv')
    acts=pd.read_csv(OUT/'tables'/'activations.csv');selected=pd.read_csv(OUT/'tables'/'selected_hyperparameters.csv')
    epochs=pd.DataFrame(jsonl(OUT/'logs'/'epochs.jsonl'));audits=jsonl(OUT/'logs'/'test_audit.jsonl')
    started=jsonl(OUT/'logs'/'test_started.jsonl');proto=jsonl(OUT/'logs'/'prototypes.jsonl')
    traces=jsonl(OUT/'logs'/'test_prototype_trace.jsonl');data=jsonl(OUT/'logs'/'data.jsonl')
    assert len(metrics)==48 and len(selected)==24 and len(audits)==24 and len(started)==8
    assert not metrics.duplicated(['dataset','scenario','model']).any()
    assert all(r['test_runs']==1 and r['selection_lock_sha256']==sha(OUT/'logs'/'selection_lock.json') for r in started+audits)
    assert all(r['max_target_end_minus_t']<=0 for r in audits)
    assert all(pd.Timestamp(r['started_utc'])>pd.Timestamp(lock['locked_utc']) for r in started)
    comparisons=[];phases=[];activation_summary=[];event_rows=[];bounds=[]
    for dataset,scenario in CELLS:
        sub=curves.query('dataset==@dataset and scenario==@scenario').copy()
        sub['timestamp']=pd.to_datetime(sub.date)
        cell_acts=acts.query('dataset==@dataset and scenario==@scenario').copy()
        cell_acts['timestamp']=pd.to_datetime(cell_acts.date)
        block=96 if dataset!='Weather' else 48
        for phase in ['Full','Phase-B','Phase-A-Return']:
            part=sub.loc[phase_mask(dataset,sub.timestamp,phase)]
            p=part.pivot(index='origin',columns='model',values='window_mse')
            weights=part.pivot(index='origin',columns='model',values='count')
            assert not p.isna().any().any() and weights.eq(weights.iloc[:,0],axis=0).all().all()
            mean={}
            for model,group in part.groupby('model'):
                se=group.squared_error.sum();ae=group.absolute_error.sum();count=group['count'].sum()
                mean[model]=se/count
                phases.append(dict(dataset=dataset,scenario=scenario,phase=phase,model=model,
                    mse=se/count,mae=ae/count,count=int(count),origins=len(group),
                    first_origin=int(group.origin.min()),last_origin=int(group.origin.max()),
                    first_date=group.date.iloc[0],last_date=group.date.iloc[-1]))
            for candidate,reference in PAIRS:
                gain=100*(mean[reference]-mean[candidate])/mean[reference]
                low,high=bootstrap(p[reference].to_numpy(),p[candidate].to_numpy(),weights.iloc[:,0].to_numpy(),block)
                # Numerical tie band prevents float32 reduction order at lr=0 from
                # being misrepresented as a real significant adaptation benefit.
                comparisons.append(dict(dataset=dataset,scenario=scenario,phase=phase,candidate=candidate,reference=reference,
                    mse_gain_pct=gain,ci95_low=low,ci95_high=high,significant_better=low>1e-5,
                    numeric_better=gain>1e-5,numeric_tie=abs(gain)<=1e-5,
                    block_origins=block,block_raw_steps=192,replicates=2000))
            aa=cell_acts.loc[phase_mask(dataset,cell_acts.timestamp,phase)]
            u=aa[[f'cluster_{k}' for k in range(6)]].to_numpy()
            activation_summary.append(dict(dataset=dataset,scenario=scenario,phase=phase,
                mean_known_weight=float(u[:,:3].sum(1).mean()),mean_reserved_weight=float(u[:,3:].sum(1).mean()),
                reserved_dominant_pct=float(100*(u[:,3:].sum(1)>.5).mean()),
                mean_max_weight=float(u.max(1).mean()),active_slots_end=int(aa.active_slots.iloc[-1])))
        info=next(r for r in traces if r['dataset']==dataset and r['scenario']==scenario)
        for event in info['events']:
            nearest=cell_acts.loc[cell_acts.origin==event['t']].iloc[0]
            event_rows.append(dict(dataset=dataset,scenario=scenario,date=nearest.date,
                phase='Phase-B' if phase_mask(dataset,pd.Series([nearest.timestamp]),'Phase-B')[0] else
                    ('Phase-A-Return' if phase_mask(dataset,pd.Series([nearest.timestamp]),'Phase-A-Return')[0] else 'Transition'),**event))
        bounds.append(dict(dataset=dataset,scenario=scenario,first_test_date=cell_acts.date.iloc[0],
            last_test_origin_date=cell_acts.date.iloc[-1],origins=len(cell_acts)))
    phases=pd.DataFrame(phases);comparisons=pd.DataFrame(comparisons);activation=pd.DataFrame(activation_summary)
    events=pd.DataFrame(event_rows)
    month_curve=curves.copy();month_curve['year_month']=pd.to_datetime(month_curve.date).dt.to_period('M').astype(str)
    monthly=month_curve.groupby(['dataset','scenario','model','year_month']).agg(
        squared_error=('squared_error','sum'),absolute_error=('absolute_error','sum'),
        count=('count','sum'),origins=('origin','count')).reset_index()
    monthly['mse']=monthly.squared_error/monthly['count'];monthly['mae']=monthly.absolute_error/monthly['count']
    monthly['total_se_share']=monthly.squared_error/monthly.groupby(['dataset','scenario','model']).squared_error.transform('sum')
    monthly.to_csv(OUT/'tables'/'monthly_metrics.csv',index=False)
    phases.to_csv(OUT/'tables'/'phase_metrics.csv',index=False)
    comparisons.to_csv(OUT/'tables'/'phase_bootstrap.csv',index=False)
    activation.to_csv(OUT/'tables'/'phase_activation.csv',index=False)
    events.to_csv(OUT/'tables'/'slot_activation_events.csv',index=False)
    pd.DataFrame(bounds).to_csv(OUT/'tables'/'test_bounds.csv',index=False)
    epochs.to_csv(OUT/'tables'/'epochs.csv',index=False)
    training=epochs.groupby(['dataset','scenario','model']).agg(epochs=('epoch','max'),
        selected_epoch=('best_epoch','last'),train_windows=('train_windows','first'),val_windows=('validation_windows','first')).reset_index()
    assert len(training)==24
    training.to_csv(OUT/'tables'/'training_summary.csv',index=False)
    full=comparisons.query("phase=='Full'");b=comparisons.query("phase=='Phase-B'")
    returned=comparisons.query("phase=='Phase-A-Return'")
    global_full=full.query("reference=='TTA_Robust_K1'")
    static_full=full.query("reference=='S3_Base'");static_b=b.query("reference=='S3_Base'")
    keep=(static_full.mse_gain_pct.median()>=1.5 and static_b.mse_gain_pct.median()>=1.5 and
          global_full.numeric_better.all() and global_full.significant_better.sum()>=6)
    verdict='A. 效果显著、逻辑硬核，强烈建议保留定稿' if keep else 'B. 建议更换第 4 章'
    def wins(frame):return f'{int(frame.numeric_better.sum())}/8 数值胜出，{int(frame.significant_better.sum())}/8 显著胜出，{int(frame.numeric_tie.sum())}/8 数值持平'
    def gain(dataset,scenario,phase,reference):
        r=comparisons.query('dataset==@dataset and scenario==@scenario and phase==@phase and reference==@reference').iloc[0]
        return f'{r.mse_gain_pct:+.2f}% [{r.ci95_low:+.2f}, {r.ci95_high:+.2f}]'
    def mse(dataset,scenario,phase,model):
        r=phases.query('dataset==@dataset and scenario==@scenario and phase==@phase and model==@model').iloc[0]
        return r.mse
    plt.rcParams.update({'font.size':8,'axes.grid':True,'grid.alpha':.2})
    fig,axes=plt.subplots(4,2,figsize=(15,14),constrained_layout=True)
    for row,dataset in enumerate(SPLITS):
        for col,scenario in enumerate(['C1','C2']):
            ax=axes[row,col];sub=curves.query('dataset==@dataset and scenario==@scenario')
            for model,label in LABELS.items():
                group=sub.query('model==@model')
                ax.plot(pd.to_datetime(group.date),group.cumulative_mse,label=label,lw=1.3)
            dates=pd.to_datetime(sub.query("model=='S3_Base'").date).reset_index(drop=True)
            for phase,color,title in [('Phase-B','#ffddbb','B'),('Phase-A-Return','#ccebdc','A return')]:
                hit=phase_mask(dataset,dates,phase)
                if hit.any():
                    ax.axvspan(dates[hit].min(),dates[hit].max(),color=color,alpha=.35,label=title)
            ax.set_title(dataset+' / '+scenario);ax.set_ylabel('Cumulative normalized MSE');ax.tick_params(axis='x',rotation=25)
    axes[0,0].legend(fontsize=7,ncol=2)
    fig.savefig(OUT/'figures'/'seasonal_cumulative_mse.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(4,2,figsize=(15,14),constrained_layout=True);heat=[]
    for row,dataset in enumerate(SPLITS):
        for col,scenario in enumerate(['C1','C2']):
            sub=acts.query('dataset==@dataset and scenario==@scenario').copy()
            sub['year_month']=pd.to_datetime(sub.date).dt.to_period('M').astype(str)
            matrix=sub.groupby('year_month')[[f'cluster_{k}' for k in range(6)]].mean().T
            ax=axes[row,col];im=ax.imshow(matrix,aspect='auto',vmin=0,vmax=1,cmap='magma')
            ax.set_xticks(range(len(matrix.columns)),matrix.columns,rotation=45,ha='right')
            ax.set_yticks(range(6),['known 0','known 1','known 2','new 3','new 4','new 5'])
            ax.axhline(2.5,color='cyan',lw=.8);ax.grid(False);ax.set_title(dataset+' / '+scenario)
            for month,values in matrix.items():
                for k,value in enumerate(values):heat.append(dict(dataset=dataset,scenario=scenario,year_month=month,slot=k,mean_weight=value))
    fig.colorbar(im,ax=axes.ravel().tolist(),label='Mean soft membership',shrink=.4)
    fig.savefig(OUT/'figures'/'monthly_slot_heatmap.png',dpi=170);plt.close(fig)
    pd.DataFrame(heat).to_csv(OUT/'tables'/'monthly_heatmap_source.csv',index=False)
    started_at=pd.Timestamp(conf['started_utc']);completed_at=pd.Timestamp(conf['completed_utc'])
    lines=['# 方案一 v4 跨季节强漂移裁定报告','',f'**{verdict}。**','',
        f'全年K6相对静态S3的MSE降幅中位数为 **{static_full.mse_gain_pct.median():+.2f}%**，范围[{static_full.mse_gain_pct.min():+.2f}%, {static_full.mse_gain_pct.max():+.2f}%]；{wins(static_full)}。反季节Phase-B降幅中位数 **{static_b.mse_gain_pct.median():+.2f}%**；{wins(static_b)}。',
        f'K6相对Robust K1：全年 {wins(global_full)}；原季节回归段 {wins(returned.query("reference==\'TTA_Robust_K1\'"))}。这决定了簇分支是否提供足够稳定的额外收益，不能只把强基座超越B1记作第4章贡献。',
        '裁定规则在测试锁定前写入adjudication_policy.json：A须同时满足全年与Phase-B相对S3的单元降幅中位数≥1.5%，且相对Robust K1全年8/8数值胜出、至少6/8显著胜出，否则B。该规则是保守研究取舍，统计结果仍以全部透明表格为准。',
        '反季节与回归段使用真实月份、原始真实标签，不对clean加入合成偏置或缩放。训练标准化只拟合前段；测试标签仅用于最终评分和事后统计。季节往返发生在自然原始时间顺序，未拼接/打乱数据。','',
        '## 表1：完整测试流全部48行指标','',
        '| 数据集 | 场景 | 方法 | MSE | MAE | 评分起点 |','|---|---|---|---:|---:|---:|']
    for r in metrics.itertuples():lines.append(f'| {r.dataset} | {r.scenario} | {r.model} | {r.mse:.6f} | {r.mae:.6f} | {r.scored_origins} |')
    lines+=['', '| 数据集 | 场景 | K6 vs B1 | K6 vs S3 | K6 vs Naive K1 | K6 vs Robust K1 |','|---|---|---|---|---|---|']
    for dataset,scenario in CELLS:
        lines.append(f'| {dataset} | {scenario} | '+' | '.join(gain(dataset,scenario,'Full',ref) for ref in ['B1','S3_Base','TTA_Naive_K1','TTA_Robust_K1'])+' |')
    lines+=['', '百分数为MSE降幅，正数越大越好；方括号为成对循环移动块Bootstrap 95%区间，2000次重采样，固定192原始步块长：小时数据96个评分起点，Weather为48个起点。按有效真实标签点数加权，未做多重比较校正。数值胜出与显著胜出分别要求降幅、区间下界超过1e-5个百分点（相对MSE为1e-7）的浮点持平带，避免lr=0时不同误差归约顺序产生的舍入差被夸大成显著收益；原始差值及区间不修饰、不替换。仅反映固定训练权重下测试流时间片段的不确定性。','',
        '## 表2：反季节强漂移Phase-B','',
        '| 数据集 | 场景 | S3 MSE | Robust K1 MSE | K6 MSE | K6 vs S3 | K6 vs Robust K1 |','|---|---|---:|---:|---:|---|---|']
    for dataset,scenario in CELLS:
        lines.append(f'| {dataset} | {scenario} | '+ ' | '.join(f'{mse(dataset,scenario,"Phase-B",m):.6f}' for m in ['S3_Base','TTA_Robust_K1','TTA_Cluster_Full'])+
            f' | {gain(dataset,scenario,"Phase-B","S3_Base")} | {gain(dataset,scenario,"Phase-B","TTA_Robust_K1")} |')
    lines+=['', 'Phase-B月份：ETTh1/ETTh2为12、1、2月；AQShunyi为11、12、1、2月；Weather为6、7、8月。按预测起点月份归属，96步目标可能跨月；不把跨月目标截短。','',
        '## 表3：原季节回归Phase-A-Return','',
        '| 数据集 | 场景 | S3 MSE | Robust K1 MSE | K6 MSE | K6 vs S3 | K6 vs Robust K1 |','|---|---|---:|---:|---:|---|---|']
    for dataset,scenario in CELLS:
        lines.append(f'| {dataset} | {scenario} | '+' | '.join(f'{mse(dataset,scenario,"Phase-A-Return",m):.6f}' for m in ['S3_Base','TTA_Robust_K1','TTA_Cluster_Full'])+
            f' | {gain(dataset,scenario,"Phase-A-Return","S3_Base")} | {gain(dataset,scenario,"Phase-A-Return","TTA_Robust_K1")} |')
    lines+=['', '回归月份：ETTh1/ETTh2为次年6~9月；AQShunyi为次年4~8月；Weather为10~11月。回归季节并不保证传感器分布与训练季完全相同；本表是自然回归的性能检验，不是旧簇记忆的直接因果证明。','',
        '## 动态槽位是否如设想保护了旧季节','',
        '| 数据集 | 场景 | 阶段 | 原槽0~2平均权重 | 新槽3~5平均权重 | 新槽占主导比例 |','|---|---|---|---:|---:|---:|']
    for r in activation.itertuples():lines.append(f'| {r.dataset} | {r.scenario} | {r.phase} | {r.mean_known_weight:.3f} | {r.mean_reserved_weight:.3f} | {r.reserved_dominant_pct:.1f}% |')
    lines+=['', '| 数据集 | 场景 | 首次新槽启用时间 | 启用阶段 | 启用槽位数 |','|---|---|---|---|---:|']
    for dataset,scenario in CELLS:
        sub=events.query('dataset==@dataset and scenario==@scenario') if len(events) else events
        lines.append(f'| {dataset} | {scenario} | {sub.date.iloc[0] if len(sub) else "未启用"} | {sub.phase.iloc[0] if len(sub) else "无"} | {len(sub)} |')
    lines+=['', '不能保证0~2原槽“丝毫不受污染”：top-3重叠权重允许新旧簇同时更新，全局分支也始终接收反馈；最近原型EMA可以修改原槽位置。新槽可能在入冬前就因噪声、负荷波动或阈值紧而耗尽。只有实际激活表与回归段优势支持时，才可称存在相关抗遗忘证据，仍需无预留槽/无EMA消融才能识别机制贡献。',
        '实际观察：ETTh2 C2在2016-11-28即激活槽3，12-02即用完三预留槽；AQShunyi C2的槽4/5反而在2014年5月原季节回归时才激活。Weather C1回归段新槽平均权重高于其Phase-B，未出现普遍“冬季新槽、夏季旧槽”的指定语义。以上只是无监督几何分配，不具有天然季节标签。','',
        '![季节累计误差](runs_v4_drift/figures/seasonal_cumulative_mse.png)','',
        '阴影B为反季节，A return为原季节回归。累计曲线可能掩盖局部变化；phase_metrics与逐起点误差表提供未压缩数据。','',
        '![月份槽位隶属度](runs_v4_drift/figures/monthly_slot_heatmap.png)','',
        '槽位编号仅在同单元内有意义；不同数据集/场景的KMeans编号不对齐。热图颜色为平均权重，不等同于该槽参数更新次数。','',
        '## 严格因果与缓存审计','',
        f'门禁{gate["tests"]}项通过，CPU/CUDA未来99999/未来mask篡改后预测、路由、原型及参数字节相同，最大误差0.0；强制激活预留槽并执行EMA、零初始化等于S3、未激活簇带旧动量仍grad=None/参数不变均有断言。八个已训练真实单元另做不评分未来篡改复验，全部通过。',
        f'原版DUET eval批量语义检查的单样本/分批最大差为{gate["eval_batch_vs_single_max_error"]}；因此统一单样本前向，静态S3与TTA严格引用同一y_base缓存。缓存条目s仅切obs[s-96:s]，反馈只读obs[:t]/mask[:t]，所有成熟与部分目标半开区间终点≤t。未来编码虽预提取但每个历史输出由自己的前缀独立确定。',
        '动态原型在描述符时间序列中逐起点observe：先按训练阈值必要时启用新槽，再对最近槽0.995/0.005球面EMA，然后top-3/0.12路由。缓存中逐时刻路由轨迹仅由当时及更早描述符构成；每个反馈批按更新时刻原型快照只读重路由历史描述符，不对历史窗口重做EMA，避免原型时间倒退与重复观察。所有候选/模型使用相同无标签动态轨迹。',
        '6个完整回放窗口t-96-24i(i=0..5)+t-24前24步；小时数据每24步更新，Weather每48步。两步Adam，梯度范数裁剪1.0；0.5MSE+0.5Huber；全局L2位移锚定系数anchor、激活簇3×anchor。未激活指整个回放批都无权重的模块，批内样本激活集合的并集可能超过3。',
        '每个方法拥有global校准器；K6另有6个簇分支，Naive K1不做缺失/尖峰反馈过滤，Robust K1与K6使用v2双判据掩码。8维QR基包含96/24/12采样点谐波，channel_wave为每通道独立8系数，波形乘当前有效输入标准差（下界0.1）。注意Weather为10分钟采样，这些谐波对应16/4/2小时，并非24小时与12小时；严格采用指定公式，并将这一物理频率限制保留。',
        '描述符统计矩和通道平均融合隐向量先分别L2归一化，各乘0.7071再整体归一化。训练段KMeans3/n_init10，样本最近余弦相似度5%分位数确定tau_new，另留3个未初始化槽。阈值与中心不读取验证/测试标签。训练描述符采用批量64，而在线采用单样本；eval批量语义差异是阈值校准的一项限制，预留槽可能因此过早触发，不能把每次触发解释成发现新季节。',
        f'全部八单元验证结束后锁定时间 {lock["locked_utc"]}，锁定前测试运行数0；每个测试单元启动时间和锁定SHA256见test_started.jsonl，每方法只运行1次。测试从训练原型与零校准器状态启动，不沿用验证期原型/参数。',
        '干净序列只做训练段标准化，不注入人工目标漂移；C1/C2只污染obs。AQ原生NaN输入保留，目标按有效点评分，不删除含缺失的整个窗口。验证阶段传给训练/选参的值数组裁至val_end；为固定同一持久损坏流，文件生成器按指定end建立损坏随机计划，计划不依赖任何未来传感数值。',
        f'完整训练+验证网格+测试主运行 {(completed_at-started_at).total_seconds()/60:.2f} 分钟：{started_at.tz_convert("Asia/Shanghai")} 至 {completed_at.tz_convert("Asia/Shanghai")}。设备{conf["gpu"]}。24个新基座缓存仅留本地，旧v2/v3及DUET源码不修改。','',
        '## 固定切分、时间边界与选参','',
        '| 数据集 | train_end | val_end | test_end | 起点步长 | 测试首起点 | 测试末起点 |','|---|---:|---:|---:|---:|---|---|']
    for dataset in SPLITS:
        te,ve,end,stride=SPLITS[dataset];r=next(r for r in bounds if r['dataset']==dataset)
        lines.append(f'| {dataset} | {te} | {ve} | {end} | {stride} | {r["first_test_date"]} | {r["last_test_origin_date"]} |')
    lines+=['', '表中末日期是预测起点，最终标签延伸其后96步。ETT与AQ测试8640个原始步、Weather25920步；原始Weather时间戳含间隔偏移，所以实际日期与按144点/天粗算不完全相同，严格保留指定索引而非移动数据迎合日期描述。',
        '骨干512宽、完整2层通道Transformer、RevIN前原始水平路由；epochs上限15、patience4、batch64，验证MAE早停；训练/验证/测试同单元起点步长一致。时间路由与其平衡损失、S3双层级Huber一致性0.05沿用前轮。ETTh2采用沿用训练函数的非ETTh1默认离线Adam lr=0.001；ETTh1=0.0005，其余0.001。','',
        '| 数据集 | 场景 | 方法 | lr | anchor | 验证MSE |','|---|---|---|---:|---:|---:|']
    for r in selected.itertuples():lines.append(f'| {r.dataset} | {r.scenario} | {r.model} | {r.lr:g} | {r.anchor:g} | {r.mse:.6f} |')
    lines+=['', '完整240候选验证成绩见validation_grid.csv；静态保护lr=0若入选意味着验证不支持适应，不应称其产生在线学习收益。验证/测试表现可能因季节差异而不一致，不以测试成绩重选候选。','',
        '| 数据集 | 场景 | 基座 | 实际轮数 | 入选轮次 | 训练窗口 | 验证窗口 |','|---|---|---|---:|---:|---:|---:|']
    for r in training.itertuples():lines.append(f'| {r.dataset} | {r.scenario} | {r.model} | {r.epochs} | {r.selected_epoch} | {r.train_windows} | {r.val_windows} |')
    lines+=['', '## 真实误差的月份构成','',
        '为避免把自然季节切分等同于预设的强漂移发生时刻，额外列出ETTh2静态S3在2017年4~5月过渡段的误差占比；monthly_metrics.csv保留所有方法的逐月MSE、MAE、误差总量。', '',
        '| 数据集 | 场景 | 2017-04~05占全年S3平方误差比例 |','|---|---|---:|']
    for scenario in ['C1','C2']:
        m=monthly.query("dataset=='ETTh2' and scenario==@scenario and model=='S3_Base'")
        fraction=m.loc[m.year_month.isin(['2017-04','2017-05']),'total_se_share'].sum()
        lines.append(f'| ETTh2 | {scenario} | {fraction:.2%} |')
    lines+=['', '保留原始真实标签，不修剪原始数据高峰或修改标签迎合季节叙述；因此峰值误差出现于春季过渡也如实记录，反季节专项表比全年平均更直接回答指定的严冬检验。', '',
        '## 限制与复现','',
        '这是一套固定种子、八个场景的裁定探测，不是多种子独立确认。全局与簇模型分别验证选参，差异包含超参选择；与v3相比同时改变季节切分、骨干训练、谐波参数化、描述符与动态原型，不能据跨版本差异锁定单一因果根因。月份划分代表自然季节，不保证所有通道都发生强漂移；事后natural_drift_statistics.json记录真实分布变化，不能把“强漂移”文字设定当作实测漂移强度。','',
        '```powershell',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/test_v4_causality.py',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/run_v4_drift.py',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/verify_v4.py',
        '& D:/Miniconda3/envs/pytorch/python.exe experiments_cluster_tta/export_v4.py','```','',
        '主脚本已有run_config时拒绝复跑，避免覆盖一次性测试证据；独立重现实验需隔离checkout/新输出目录。24个缓存权重被已有全局*.pt/*.pth规则忽略，不上传Git。代码、JSON/CSV、PNG和本报告提交，运行权重留本机可核验。']
    (BASE/'方案一_v4跨季节强漂移裁定报告.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    (OUT/'logs'/'adjudication_result.json').write_text(json.dumps(dict(verdict=verdict,
        median_full_gain_pct=float(static_full.mse_gain_pct.median()),median_phaseB_gain_pct=float(static_b.mse_gain_pct.median()),
        global_numeric_wins=int(global_full.numeric_better.sum()),global_significant_wins=int(global_full.significant_better.sum())),ensure_ascii=False,indent=2),encoding='utf-8')
    print(verdict,'; exported 48 full metrics, 144 phase metrics, 96 paired confidence intervals')

if __name__=='__main__':main()
