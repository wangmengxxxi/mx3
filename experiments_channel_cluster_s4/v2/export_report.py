"""Score-file-only reporting: never loads a model, a checkpoint or test inputs."""
import itertools
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'runs_v2'
MODELS=['B0','B1','S3_Base','S4_Dense_NoCluster','S4_Cluster_Full']
DATASETS=['ETTh1','ETTh2','AQShunyi','Weather']
SCENARIOS=['C1','O1','O2']
PAIRS=[('S3_Base','B1'),('S4_Cluster_Full','B1'),
       ('S4_Cluster_Full','S3_Base'),('S4_Cluster_Full','S4_Dense_NoCluster')]

def save_json(path,data):
    def strict(v):
        if isinstance(v,dict):return {k:strict(x) for k,x in v.items()}
        if isinstance(v,list):return [strict(x) for x in v]
        if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
        return v
    path.write_text(json.dumps(strict(data),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def interval(x):
    return [float(v) for v in np.nanquantile(x,[.025,.975])]

def bootstrap_totals(a,block,reps,rng):
    """Paired circular moving-block bootstrap; last block trimmed to original n.

    a: origin x model x {squared-error,count,fault-error,fault-count}.
    Every model and metric shares the exact resampling indices.
    """
    n=len(a);block=min(block,n);full,rem=divmod(n,block)
    cs=np.concatenate([np.zeros_like(a[:1]),np.cumsum(np.concatenate([a,a],0),0)],0)
    result=np.zeros((reps,)+a.shape[1:])
    for size in [block]*full+([rem] if rem else []):
        starts=rng.integers(0,n,size=reps)
        result+=cs[starts+size]-cs[starts]
    return result

def all_statistics(config,metrics):
    rng=np.random.default_rng(2021)
    pair_rows=[];fault_rows=[];boot={};observed={}
    for ds,sc in itertools.product(DATASETS,SCENARIOS):
        frames=[pd.read_csv(OUT/'scores'/f'{ds}_{sc}_{k}.csv') for k in MODELS]
        for f in frames[1:]:assert np.array_equal(f.origin,frames[0].origin)
        stride=int(np.diff(frames[0].origin).min())
        a=np.stack([f[['se','count','fault_se','fault_count']].values for f in frames],1)
        total=a.sum(0)
        b=bootstrap_totals(a,max(1,int(np.ceil(config['bootstrap_block_steps']/stride))),
                           config['bootstrap_replicates'],rng)
        bm=b[:,:,0]/b[:,:,1]
        bf=np.divide(b[:,:,2],b[:,:,3],out=np.full_like(b[:,:,2],np.nan),where=b[:,:,3]>0)
        mse=total[:,0]/total[:,1]
        fm=np.divide(total[:,2],total[:,3],out=np.full(5,np.nan),where=total[:,3]>0)
        boot[ds,sc]=(bm,bf);observed[ds,sc]=(mse,fm)
        for k in range(5):
            row=metrics[(metrics.dataset==ds)&(metrics.scenario==sc)&(metrics.model==MODELS[k])]
            assert len(row)==1 and abs(row.mse.iloc[0]-mse[k])<1e-10
            if sc!='C1':
                fault_rows.append(dict(dataset=ds,scenario=sc,model=MODELS[k],fault_mse=fm[k],
                    fault_targets=int(total[k,3]),fault_origins=int((a[:,k,3]>0).sum()),
                    total_origins=len(a)))
        for new,ref in PAIRS:
            i,j=MODELS.index(new),MODELS.index(ref)
            delta=mse[j]-mse[i]; gain=1-mse[i]/mse[j]
            lo,hi=interval(bm[:,j]-bm[:,i]);rl,rh=interval(1-bm[:,i]/bm[:,j])
            r=dict(dataset=ds,scenario=sc,new=new,reference=ref,mse_delta=delta,
                   delta_ci_low=lo,delta_ci_high=hi,relative_gain=gain,
                   gain_ci_low=rl,gain_ci_high=rh,significant_win=lo>0,
                   significant_loss=hi<0,origins=len(a),block_original_steps=config['bootstrap_block_steps'])
            if sc!='C1':
                fl,fh=interval(bf[:,j]-bf[:,i]);frl,frh=interval(1-bf[:,i]/bf[:,j])
                r.update(fault_gain=1-fm[i]/fm[j],fault_delta=fm[j]-fm[i],
                         fault_delta_ci_low=fl,fault_delta_ci_high=fh,
                         fault_gain_ci_low=frl,fault_gain_ci_high=frh)
            pair_rows.append(r)
    pair=pd.DataFrame(pair_rows);fault=pd.DataFrame(fault_rows)
    pair.to_csv(OUT/'paired_bootstrap.csv',index=False)
    fault.to_csv(OUT/'outage_fault_metrics.csv',index=False)
    aggregates=[]
    for scope,scenarios in [('all',SCENARIOS),('long_outage',['O1','O2']),('transient',['C1'])]:
        cells=list(itertools.product(DATASETS,scenarios))
        for new,ref in PAIRS:
            i,j=MODELS.index(new),MODELS.index(ref)
            gains=np.array([1-observed[c][0][i]/observed[c][0][j] for c in cells])
            dist=np.mean([1-boot[c][0][:,i]/boot[c][0][:,j] for c in cells],0)
            lo,hi=interval(dist)
            r=dict(scope=scope,new=new,reference=ref,cells=len(cells),
                   mean_relative_gain=float(gains.mean()),ci_low=lo,ci_high=hi,
                   wins=int((gains>0).sum()),significant_wins=int(sum(
                       interval(boot[c][0][:,j]-boot[c][0][:,i])[0]>0 for c in cells)))
            if scope=='long_outage':
                fd=np.mean([1-boot[c][1][:,i]/boot[c][1][:,j] for c in cells],0)
                fl,fh=interval(fd)
                r.update(mean_fault_gain=float(np.mean([1-observed[c][1][i]/observed[c][1][j] for c in cells])),
                         fault_ci_low=fl,fault_ci_high=fh)
            aggregates.append(r)
    agg=pd.DataFrame(aggregates);agg.to_csv(OUT/'aggregate_bootstrap.csv',index=False)
    return pair,fault,agg

def save_json(path,data):
    def strict(v):
        if isinstance(v,dict):return {k:strict(x) for k,x in v.items()}
        if isinstance(v,list):return [strict(x) for x in v]
        if isinstance(v,(float,np.floating)):return float(v) if np.isfinite(v) else None
        return v
    path.write_text(json.dumps(strict(data),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def physical_audit(config):
    records=[];pairs=[]
    for ds in DATASETS:
        frame=pd.read_csv(OUT/'memberships'/f'{ds}_O2.csv',index_col=0)
        u=frame.filter(like='cluster_').values;gate=frame.g_gate.values
        assert np.allclose(u.sum(1),gate,atol=1e-6) and (u>=0).all() and ((u>0).sum(1)<=2).all()
        meta=json.loads((OUT/'audit'/f'{ds}_O2_data.json').read_text(encoding='utf-8'))
        corr=np.asarray(meta['correlation']);ij=np.triu_indices(len(u),1);association=(u@u.T)[ij];r=corr[ij]
        strong=r>=.50;weak=r<.20
        sm=float(association[strong].mean()) if strong.any() else float('nan')
        wm=float(association[weak].mean()) if weak.any() else float('nan')
        records.append(dict(dataset=ds,scenario='O2',strong_pairs=int(strong.sum()),weak_pairs=int(weak.sum()),
            strong_mean=sm,weak_mean=wm,coupling_margin=sm-wm,passes=bool(sm-wm>.08)))
        for q,(i,j) in enumerate(zip(*ij)):
            pairs.append(dict(dataset=ds,channel_i=frame.index[i],channel_j=frame.index[j],abs_R_train=r[q],
                effective_association=association[q],group='strong' if strong[q] else 'weak' if weak[q] else 'middle'))
    save_json(OUT/'physical_interpretability.json',records)
    pd.DataFrame(records).to_csv(OUT/'physical_interpretability.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'physical_pairs.csv',index=False)
    return records

def figures():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    fig,axes=plt.subplots(1,4,figsize=(17,8),layout='constrained')
    for ax,ds in zip(axes,DATASETS):
        frame=pd.read_csv(OUT/'memberships'/f'{ds}_O2.csv',index_col=0)
        u=frame.filter(like='cluster_');g=frame.g_gate.values
        values=np.column_stack([u.values,g])
        labels=[f'{c.split(" (")[0]}  g={v:.3f}' for c,v in zip(frame.index,g)]
        im=ax.imshow(values,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
        ax.set(yticks=range(len(labels)),yticklabels=labels,xticks=range(values.shape[1]),
            xticklabels=[str(i+1) for i in range(u.shape[1])]+['gate'],xlabel='Cluster / gate',title=ds+' / O2')
    fig.colorbar(im,ax=axes,shrink=.55,label='Effective membership / learned gate')
    fig.suptitle('Fixed O2: U_eff and learned channel gates (all datasets)')
    fig.savefig(OUT/'figures'/'channel_cluster_heatmap.png',dpi=180);plt.close(fig)
    rows=[]
    fig,axes=plt.subplots(4,2,figsize=(17,14),layout='constrained')
    for axs,ds in zip(axes,DATASETS):
        c=json.loads((OUT/'cases'/f'{ds}_O2.json').read_text(encoding='utf-8'))
        clean=np.array(c['clean'],float);hist=np.arange(-96,0);future=np.arange(96)
        for ax in axs:
            ax.plot(np.arange(-96,96),clean,color='black',label='Clean (diagnostic only)',lw=1.2)
            ax.axvline(0,color='gray',ls=':',lw=1);ax.axvspan(-96,-1,color='gray',alpha=.1)
            ax.grid(alpha=.15);ax.set(xlabel='Steps relative to origin',ylabel='Train-standardized value')
        axs[0].plot(hist,c['v1_s4_input'],color='#b02a37',label='v1 Cluster input')
        axs[0].plot(future,c['v1_s4_prediction'],color='#b02a37',label='v1 Cluster forecast')
        for prefix,color,label in [('s3','#d78a00','v2 S3'),('dense','#5074aa','v2 Dense'),('s4','#087f5b','v2 Cluster')]:
            for ax in ([axs[0],axs[1]] if prefix=='s4' else [axs[1]]):
                ax.plot(hist,c[prefix+'_input'],color=color,ls='--',label=label+' input')
                ax.plot(future,c[prefix+'_prediction'],color=color,label=label+' forecast')
        axs[0].set_title(f"{ds} / {c['name']} / origin {c['origin']}: v1 vs v2")
        axs[1].set_title(f"{ds}: v2 S3 / Dense / Cluster")
        for ax in axs:ax.legend(fontsize=7,loc='best',ncols=2)
        row=dict(dataset=ds,origin=c['origin'],channel=c['name'])
        for prefix in ['v1_s4','s3','dense','s4']:
            pred=np.array(c[prefix+'_prediction']);ok=np.isfinite(clean[96:])
            rec=np.array(c[prefix+'_input']);okr=np.isfinite(clean[:96])
            row[prefix+'_forecast_mse']=float(((pred[ok]-clean[96:][ok])**2).mean())
            row[prefix+'_input_mse']=float(((rec[okr]-clean[:96][okr])**2).mean())
        rows.append(row)
    fig.savefig(OUT/'figures'/'outage_recovery_case.png',dpi=160);plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'case_metrics.csv',index=False)
    return rows

def markdown(df):
    f=df.copy()
    for c in f:
        if pd.api.types.is_float_dtype(f[c]):f[c]=f[c].map(lambda x:f'{x:.6f}' if np.isfinite(x) else '—')
    return '| '+' | '.join(map(str,f.columns))+' |\n| '+' | '.join(['---']*len(f.columns))+' |\n'+'\n'.join(
        '| '+' | '.join(map(str,row))+' |' for row in f.itertuples(index=False,name=None))
def pct(v):return f'{v*100:+.2f}%'
def ci(a,b):return f'[{pct(a)}, {pct(b)}]'

def main():
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    config=read(OUT/'config.json');runtime=read(OUT/'runtime.json');assert runtime['complete']
    metrics=pd.read_csv(OUT/'metrics.csv');selection=pd.read_csv(OUT/'selection.csv')
    assert len(metrics)==len(selection)==60
    pair,fault,agg=all_statistics(config,metrics)
    physical=physical_audit(config);cases=figures()
    logs=[json.loads(line) for line in (OUT/'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
    save_json(OUT/'training_log_full.json',logs)
    def ar(scope,ref):return agg[(agg.scope==scope)&(agg.new=='S4_Cluster_Full')&(agg.reference==ref)].iloc[0]
    net=ar('long_outage','S3_Base');dense=ar('long_outage','S4_Dense_NoCluster')
    c1=pair[(pair.scenario=='C1')&(pair.new=='S4_Cluster_Full')&(pair.reference=='S3_Base')]
    ledgers=[]
    for ds,sc in itertools.product(DATASETS,SCENARIOS):
        row=read(OUT/'audit'/f'{ds}_{sc}_test_ledger.json')
        ledgers.append(dict(dataset=ds,scenario=sc,status=row['status'],valid_test_passes=row['valid_test_passes'],
            invalidated_test_passes=row['invalidated_test_passes'],literal_single_test_pass=row['literal_single_test_pass'],origins=row['origins']))
    pd.DataFrame(ledgers).to_csv(OUT/'test_passes.csv',index=False)
    criteria=dict(outage_overall_gain_ge_5pct=bool(net.mean_relative_gain>=.05),
        outage_fault_gain_ge_10pct=bool(net.mean_fault_gain>=.10),
        outage_s3_ci_lower_gt_zero=bool(net.ci_low>0),
        cluster_vs_dense_wins_and_net_gain=bool(dense.wins>dense.cells/2 and dense.mean_relative_gain>0 and dense.ci_low>0),
        c1_each_cell_regression_le_1pct=bool((c1.relative_gain>=-.01).all()),
        coupling_margin_passes_ge_3_of_4=sum(r['passes'] for r in physical)>=3,
        literal_single_test_pass=all(r['literal_single_test_pass'] and r['valid_test_passes']==1 and r['invalidated_test_passes']==0 for r in ledgers))
    verdict='通过全部七项门槛，支持作为第四章候选方案' if all(criteria.values()) else '未通过全部七项门槛，不支持宣称第四章方案已获完整验证'
    save_json(OUT/'verdict.json',dict(verdict=verdict,criteria=criteria,long_outage_gain=float(net.mean_relative_gain),
        fault_gain=float(net.mean_fault_gain),cluster_gain=float(dense.mean_relative_gain),cluster_wins=int(dense.wins),
        coupling_passes=sum(r['passes'] for r in physical)))
    summary=[]
    for _,r in agg.iterrows():
        summary.append(dict(scope=r.scope,new=r.new,reference=r.reference,wins=f'{r.wins}/{r.cells}',
            significant_wins=f'{r.significant_wins}/{r.cells}',gain=pct(r.mean_relative_gain),CI=ci(r.ci_low,r.ci_high)))
    detail=pair.copy()
    detail['gain']=detail.relative_gain.map(pct);detail['95% CI']=[ci(a,b) for a,b in zip(detail.gain_ci_low,detail.gain_ci_high)]
    detail['fault_gain']=detail.fault_gain.map(lambda x:pct(x) if np.isfinite(x) else '—')
    detail['fault 95% CI']=[ci(a,b) if np.isfinite(a) else '—' for a,b in zip(detail.fault_gain_ci_low,detail.fault_gain_ci_high)]
    fault_compare=detail[(detail.scenario!='C1')&(detail.new=='S4_Cluster_Full')&(detail.reference=='S3_Base')]
    c1_table=detail[(detail.scenario=='C1')&(detail.new=='S4_Cluster_Full')&(detail.reference=='S3_Base')]
    winners=metrics.loc[metrics.groupby(['dataset','scenario']).mse.idxmin(),['dataset','scenario','model','mse']]
    winners.to_csv(OUT/'cell_winners.csv',index=False)
    channels=pd.concat([pd.read_csv(OUT/'scores'/f'{ds}_{sc}_channel_metrics.csv') for ds,sc in itertools.product(DATASETS,SCENARIOS)],ignore_index=True)
    channels.to_csv(OUT/'channel_metrics.csv',index=False)
    focus=metrics[((metrics.dataset=='ETTh2')&metrics.scenario.isin(['O1','O2']))|((metrics.dataset=='AQShunyi')&(metrics.scenario=='C1'))]
    v1=pd.read_csv(HERE.parent/'runs_v1'/'metrics.csv')
    comparison=metrics.merge(v1[['dataset','scenario','model','mse','fault_mse']],on=['dataset','scenario','model'],suffixes=('_v2','_v1'))
    comparison['v1_to_v2_gain']=1-comparison.mse_v2/comparison.mse_v1
    comparison.to_csv(OUT/'v1_v2_comparison.csv',index=False)
    focus_v1=comparison[((comparison.dataset=='ETTh2')&comparison.scenario.isin(['O1','O2']))|((comparison.dataset=='AQShunyi')&(comparison.scenario=='C1'))]
    corruption=[]
    for ds,sc in itertools.product(DATASETS,SCENARIOS):
        meta=read(OUT/'audit'/f'{ds}_{sc}_data.json')
        for split,r in meta['corruption'].items():corruption.append(dict(dataset=ds,scenario=sc,split=split,**r))
    pd.DataFrame(corruption).to_csv(OUT/'corruption_rates.csv',index=False)
    integrity=read(OUT/'audit'/'protected_integrity.json')
    criteria_rows=[
        ('O1/O2 总体平均MSE降幅 ≥5%',pct(net.mean_relative_gain),criteria['outage_overall_gain_ge_5pct']),
        ('O1/O2 故障通道平均降幅 ≥10%',pct(net.mean_fault_gain),criteria['outage_fault_gain_ge_10pct']),
        ('相对S3长断连汇总95% CI下界 >0',ci(net.ci_low,net.ci_high),criteria['outage_s3_ci_lower_gt_zero']),
        ('相对Dense长断连胜率 >1/2、净增益 >0、CI下界 >0',f'{dense.wins}/8; {pct(dense.mean_relative_gain)}; {ci(dense.ci_low,dense.ci_high)}',criteria['cluster_vs_dense_wins_and_net_gain']),
        ('C1每单元退化 ≤1%',f'最差降幅 {pct(c1.relative_gain.min())}',criteria['c1_each_cell_regression_le_1pct']),
        ('物理耦合margin >0.08，至少3/4通过',f'{sum(r["passes"] for r in physical)}/4',criteria['coupling_margin_passes_ge_3_of_4']),
        ('12/12严格单次测试',f'{sum(r["literal_single_test_pass"] for r in ledgers)}/12',criteria['literal_single_test_pass'])]
    sections=[f'''# 新第四章 v2 修正裁定报告

**客观裁定：{verdict}。** O1/O2 相对 S3 总体平均 MSE 降幅 {pct(net.mean_relative_gain)}，故障通道 {pct(net.mean_fault_gain)}；相对 Dense 胜出 {dense.wins}/8，净增益 {pct(dense.mean_relative_gain)}；C1 最差单元降幅 {pct(c1.relative_gain.min())}；耦合通过 {sum(r['passes'] for r in physical)}/4；12/12 单元的严格单次评估状态如下逐项披露。负收益、CI跨零与更差案例均保留。

{markdown(pd.DataFrame(criteria_rows,columns=['硬门槛','实测','通过']))}

## 预注册规则、因果范围与修正

- v2 为全新 runs_v2 的一次连续进程，无恢复、无作废重评；每单元五模型都从第一个测试起点调用 predict_causal，内部逐起点 singleton。训练和验证可批量执行。测试标签只用于最终评分及预定案例诊断，无测试更新、无测试选参。主程序锁定全部源文件SHA256并在每单元前后核对，已有目录或测试账本拒绝重跑。
- 四数据集×三场景使用同一实现和规则：seed=2021，L=H=96，DUET宽512，batch64，base_lr=0.001，基线最多15轮、patience4；K=min(N,ceil(sqrt(N))+1)，步长按采样时间间隔统一规则（小于1小时为4，否则2）。C1遮挡概率0.25，O1/O2为0.50，块长32–96，每次1至N//4通道。仅按场景损坏机制区分，不按数据集名称特判学习率、通道或聚类。
- 切分7:1:2，标准化和相关性仅使用训练段。持久流C1为30%丢包及8%±4σ脉冲；O1为48–144步离线块、目标22%；O2为96–240步离线块、目标28%；O1/O2另有5%丢包及2%脉冲。原生NaN标签不评分。检测器只读严格过去最多48个原始有效观测，软裁剪点被排除出effective。
- slow_mu/slow_scale仅从截至s的最近192个effective非脉冲点计算；少于8点为已有均值/1.0，否则中位数与0.5MAD+0.5std，下界0.03；无新有效点时保持不变。增强遮挡用同一因果idx冻结受影响无效位的x、mu、scale，边界来自origin-L-1，开头无历史为0/1。标量oracle与CPU/CUDA冻结检查通过。
- tau=softplus(tau_raw)+8，初值48；无效输入按exp(-gap/tau)衰减至慢均值；局部标准化clamp±8。每通道[z,mask]相邻排列进入groups=N编码器（2N→16N，k5→k1），解码器相同分组、末层std=1e-3。留一聚合前对角严格置零，raw_z=3*tanh(raw/3)，按慢尺度还原；窗口内ratio×anchor偏置，anchor逐位置限幅±slow_scale；conf经k5均值池化后门控，a=1.2,b=-2.2；观测位置fixed严格保持x。
- 可学习gate由训练|R|最大非对角相关初始化；U_eff=gate×Top2Softmax(cos/0.2)，收发两端均抑制孤立通道。Cluster留一潜轨迹进入簇分组k3与k5 dilation3残差块，再按目标有效隶属度汇聚；Dense使用对角置零softmax权重、发送与接收gate，无原型与簇动力学。两者共享慢基线、编码/解码、限幅及训练规则。结构项仅Cluster使用非对角(U_eff U_eff.T - clamp(|R_train|-.25,0))²均值，权重.05；不再使用均分gram正则。Dense gate同样可学习，结构项为0。
- 同单元B0、B1、S3先训练并验证选择，S4直接加载选定S3骨干。先记录epoch0验证MAE作为保底；epoch1–4冻结base仅重构，lr=.002，loss=rec_missing+.15rec_observed+.05struct；epoch5–13联合训练，collab lr=.0008、base lr=.00015，loss=task_MAE+penalty+.15rec_missing+.05align+.05struct，联合阶段patience4。rec_missing=有限训练真值且~m_aug（包括真实缺失和人工遮挡），所有轮次含epoch0统一按验证MAE取最小。教师只用训练clean因果前填；观测位重构不主导第二阶段。
- 因果性是“预测起点之前的信息可用”：历史窗口卷积、偏置和时序块允许整合整个历史窗口；不声称历史窗口内各位置也逐点在线因果。CPU/CUDA 90组未来99999及未来mask翻转，fixed/y uint8逐字节误差0；跨起点隔离、raw/raw_z留一误差≤1e-6、观测位严格相等全部断言。每单元训练后门禁仅使用验证起点。
- 解释性审计固定O2，使用训练干净有限观测对的|R|（不使用测试相关性）：强对≥.50、弱对<.20，M=U_eff U_eff.T，margin=强对均值−弱对均值；无人工列名族，不参与训练选择。缺少强/弱对时不算通过。结构先验也来源同一训练相关性，因此耦合审计体现与训练先验的一致性，不能作为独立物理因果证据。

本次计算耗时 {runtime['total_seconds']/60:.2f} 分钟（含前置门禁、训练、验证、测试与完整性核验；不含本报告绘图导出）。受保护目录共 {integrity['files']} 文件（包括runs_v1权重和审计产物）SHA256前后一致。缓存.pt由既有.gitignore忽略。环境与源码哈希在audit/。本轮没有中断或复用v1权重；v1仅用于固定案例与事后结果对照。

## 60组完整测试指标

MSE/MAE均为训练统计标准化尺度，先加总误差与有限点数再相除。C1没有人为长块故障，fault_count=0时fault_mse为空；不能从C1整体MSE声称长断连专项已通过。

{markdown(metrics)}

各单元实测最低MSE模型（仅陈列，不触发重训）：

{markdown(winners)}

## 配对块Bootstrap及Cluster与Dense消融

2000次，固定seed2021，循环移动块384原始时间步（按步长转换起点数）；同单元五模型共用重采样索引。每次先加总SE及count再相除；汇总为单元相对降幅等权平均。汇总不将数据集作为随机总体重采样，不将96步重叠预测看作独立样本。正值表示前者更优。

{markdown(pd.DataFrame(summary))}

48组逐单元完整配对比较（不省略负值）：

{markdown(detail[['dataset','scenario','new','reference','mse_delta','gain','95% CI','significant_win','significant_loss','fault_gain','fault 95% CI']])}

## 故障通道与C1安全性

故障定义固定为窗口末端原始mask gap≥24，且属于人为持久离线块。专项是这些故障通道未来96步预测MSE；未把检测器误杀作为物理断连。逐通道故障/健康MSE另完整保存channel_metrics.csv（健康指该起点未满足专项定义，不等于始终无损）。

{markdown(fault)}

S4相对S3全部8个长断连单元：

{markdown(fault_compare[['dataset','scenario','gain','95% CI','fault_gain','fault 95% CI']])}

C1逐单元安全性（要求相对S3降幅≥−1%）：

{markdown(c1_table[['dataset','gain','95% CI']])}

重点核验ETTh2 O1/O2与AQShunyi C1，完整保留五模型及前后对照；v1→v2为修正实现的描述性比较，不另算独立确认实验：

{markdown(focus)}

{markdown(focus_v1[['dataset','scenario','model','mse_v1','mse_v2','v1_to_v2_gain','fault_mse_v1','fault_mse_v2']])}

## 有效隶属度与客观耦合审计

热图固定展示四数据集O2，最后一列及行标签同时展示学到的gate；行和=gate，最多两个非零隶属度。全部12单元原始U_eff与gate保存在memberships/；不对有效隶属度重新行归一化来掩盖静默通道。

![O2有效隶属度与学习门控](runs_v2/figures/channel_cluster_heatmap.png)

{markdown(pd.DataFrame(physical))}

所有强/弱/中间相关通道对及M在physical_pairs.csv。参数预算和训练选择完整保存在selection.csv；Cluster额外具有簇动力学，故Cluster vs Dense差异是完整聚类瓶颈设计（含动力学与先验），不能归因于纯粹分配矩阵或声称严格等参数。

## 固定时间首例：v1→v2恢复与预测

完全继承v1四例的origin与channel，包含ETTh2 origin13936 MULL；v1规则是O2测试流首个末端缺失≥96步的起点，再取最小通道索引。单次评分时直接保存该起点的模型输出，不另推理、不挑收益。左列v1/v2 Cluster，右列v2 S3/Dense/Cluster；clean仅最终诊断。全部案例及历史恢复MSE、未来预测MSE均列出。

![固定首例v1与v2对比](runs_v2/figures/outage_recovery_case.png)

{markdown(pd.DataFrame(cases))}

## 严格单次账本与损坏比例

{markdown(pd.DataFrame(ledgers))}

{markdown(pd.DataFrame(corruption))}

## 局限与复核入口

单种子、单一持久流、固定块长Bootstrap不足以证明跨数据/种子普适性。v2修正明确受v1已见结果启发，仍沿用相同历史测试序列；“本轮严格单次”仅指runs_v2的执行事实，不能称为从未见过的独立测试确认。运行规则和超参在本轮测试前锁定，未依据本轮测试结果修改。相关阈值解释检验与训练先验并非独立；人工通道独立离线不等价于站点整站故障；gate初值低不保证最终仍低，实际值如图及CSV。

复核：v2/test_s4_causality_v2.py（纯合成）、v2/run_experiment.py（唯一全流程入口）、v2/audit_outputs.py（只读CSV/哈希）、v2/export_report.py（仅读评分及已存审计/案例）。runs_v2/metrics.csv为60组原始结果，paired_bootstrap.csv为48组配对结果，aggregate_bootstrap.csv为12组汇总，outage_fault_metrics.csv为40组故障结果，channel_metrics.csv为全部逐通道结果，v1_v2_comparison.csv为60组前后对比，training_log_full.json包含epoch0及每轮，audit/final_consistency.json记录终审。重新导出报告不触发测试推理。
''']
    report=HERE.parent/'新第四章_v2修正裁定报告.md'
    report.write_text('\n'.join(sections),encoding='utf-8')
    print(verdict,flush=True);print(json.dumps(criteria,ensure_ascii=False),flush=True)

if __name__=='__main__':main()

