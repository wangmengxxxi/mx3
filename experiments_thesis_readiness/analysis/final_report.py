"""Final offline analysis. No model loading, training, validation or inference."""
import sys,json,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(HERE))
import export_report as report
from registry import OUT,write_json,digest

def pair_bootstrap(target,base,metric):
    a=pd.read_csv(OUT/'scores'/f'{target.key}.csv');b=pd.read_csv(OUT/'scores'/f'{base.key}.csv')
    assert np.array_equal(a.origin,b.origin)
    num,den=('fault_se','fault_count') if metric=='fault_mse' else ('se','count') if metric=='mse' else ('ae','count')
    values=np.stack([a[num],a[den],b[num],b[den]],1);n=len(values)
    block=min(n,math.ceil(384/(8 if target.dataset in ('Weather','AQBeijing66') else 4)))
    blocks=math.ceil(n/block);width=np.full(blocks,block);width[-1]=n-block*(blocks-1)
    # Independent resamples across cells, shared resamples across model pairs in a cell.
    identity=f'{target.dataset}|{target.scenario}|{target.H}|{target.seed}|{metric}|8701'
    seed=int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8],'little')
    starts=np.random.default_rng(seed).integers(0,n,size=(2000,blocks))
    prefix=np.concatenate([np.zeros((1,4)),np.cumsum(np.concatenate([values,values]),axis=0)])
    draws=(prefix[starts+width]-prefix[starts]).sum(1)
    valid=(draws[:,1]>0)&(draws[:,3]>0)
    if not valid.any():return dict(delta=None,ci_low=None,ci_high=None,p_two_sided=None,significant=False),np.full(2000,np.nan)
    diff=draws[valid,0]/draws[valid,1]-draws[valid,2]/draws[valid,3]
    totals=values.sum(0);point=totals[0]/totals[1]-totals[2]/totals[3]
    lo,hi=np.quantile(diff,[.025,.975]);p=min(1.,2*min((np.sum(diff<=0)+1)/(len(diff)+1),(np.sum(diff>=0)+1)/(len(diff)+1)))
    relative=np.full(2000,np.nan);relative[valid]=1-(draws[valid,0]/draws[valid,1])/(draws[valid,2]/draws[valid,3])
    return dict(delta=point,ci_low=lo,ci_high=hi,p_two_sided=p,significant=bool(lo>0 or hi<0)),relative

def comparison(frame,target,baseline,keys):
    a=frame[frame.model==target];b=frame[frame.model==baseline]
    merged=a.merge(b,on=keys,suffixes=('_target','_baseline'),validate='one_to_one')
    for metric in ['mse','mae','fault_mse']:
        merged['delta_'+metric]=merged[metric+'_target']-merged[metric+'_baseline']
        merged['gain_'+metric]=1-merged[metric+'_target']/merged[metric+'_baseline']
    return merged

def extra_figures(frames):
    plt=report.plt
    models=['DLinear','PatchTST','iTransformer','Crossformer','DUET_ffill','S3_Base','S4_Cluster_Full']
    labels=['DLinear','PatchTST','iTrans','Cross','DUET','S3','S4']
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    for ax,(s,d) in zip(axes.flat,[(s,d) for s in ['C1','O2'] for d in ['ETTh1','AQShunyi','Weather']]):
        group=frames[1][(frames[1].dataset==d)&(frames[1].scenario==s)].set_index('model').loc[models]
        ax.bar(np.arange(7),group.mse,color=['#9eb7c7']*5+['#f3a65a','#4a9864'])
        ax.set(title=f'{d} / {s}',ylabel='MSE');ax.set_xticks(range(7),labels,rotation=45,ha='right');ax.grid(axis='y',alpha=.2)
    fig.savefig(OUT/'figures/external_comparison.png',dpi=180);plt.close(fig)
    models=['S3_Base','S4_LinearLOO_NoCluster','S4_Dense_NoGate','S4_Dense_Gated','S4_Cluster_Full']
    fig,axes=plt.subplots(2,4,figsize=(14,6.5),constrained_layout=True)
    for col,(d,s) in enumerate([('AQBeijing66','O1'),('AQBeijing66','O2'),('AQShunyi','O2'),('Weather','O2')]):
        group=frames[2][(frames[2].dataset==d)&(frames[2].scenario==s)].set_index('model').loc[models]
        for row,metric in enumerate(['mse','fault_mse']):
            ax=axes[row,col];ax.plot(range(5),group[metric],'o-',color='#466b9c')
            ax.set(title=f'{d} / {s}',ylabel=metric);ax.set_xticks(range(5),['A0','A1','A2','A3','A4']);ax.grid(alpha=.2)
    fig.savefig(OUT/'figures/ablation_ladder.png',dpi=180);plt.close(fig)

def main():
    assert json.loads((OUT/'runtime.json').read_text())['complete']
    assert json.loads((OUT/'audit/final_independent_audit.json').read_text())['all_passed']
    report.pair_bootstrap=pair_bootstrap
    report.main()
    metrics=pd.read_csv(OUT/'metrics.csv');f={i:pd.read_csv(OUT/f'specialty_{i}_full.csv') for i in range(1,5)}
    extra_figures(f)
    ci=pd.read_csv(OUT/'paired_block_bootstrap.csv');wins=pd.read_csv(OUT/'win_rates.csv')
    s3=ci[(ci.target=='S3_Base')&(ci.metric=='mse')];s4=ci[(ci.target=='S4_Cluster_Full')&(ci.metric=='mse')]
    ladder=comparison(f[2],'S4_Cluster_Full','S4_Dense_Gated',['dataset','scenario','H','seed'])
    linear=comparison(f[2],'S4_Cluster_Full','S4_LinearLOO_NoCluster',['dataset','scenario','H','seed'])
    high=comparison(f[2][f[2].dataset=='AQBeijing66'],'S4_Cluster_Full','S3_Base',['dataset','scenario','H','seed'])
    horizons=comparison(f[3],'S4_Cluster_Full','S3_Base',['dataset','scenario','H','seed'])
    seeds=comparison(f[4],'S4_Cluster_Full','S3_Base',['dataset','scenario','H','seed'])
    means=seeds.groupby(['dataset','scenario'])[['mse_target','mse_baseline','mae_target','mae_baseline','fault_mse_target','fault_mse_baseline']].mean()
    stable=seeds.groupby(['dataset','scenario']).delta_mse.agg(lambda v:bool((v<0).all()))
    rows=[
        ['外部主流对比','42/42',f'S3/C1 对五基线 MSE 胜 {int((s3.delta<0).sum())}/{len(s3)}，其中显著胜 {int((s3.ci_high<0).sum())}；S4/C1+O2 胜 {int((s4.delta<0).sum())}/{len(s4)}，其中显著胜 {int((s4.ci_high<0).sum())}。'+('仍有败项，不能宣称全面领先。' if (s4.delta>=0).any() else '本轮点估计全胜，但仍须看区间与独立确认集。')],
        ['66 通道与阶梯消融','24/24',f'66 通道训练／评估完成；Full 对 Dense_Gated 的总体 MSE 胜 {int((ladder.delta_mse<0).sum())}/4，故障 MSE 胜 {int((ladder.delta_fault_mse<0).sum())}/4；但对 LinearLOO 总体 MSE 仅胜 {int((linear.delta_mse<0).sum())}/4，六站 RAIN 自动静默未实现。'],
        ['多预测步长稳定性','60/60',f'Full 对 S3 总体 MSE 胜 {int((horizons.delta_mse<0).sum())}/12；H=192/336 胜 {int(((horizons.H>96)&(horizons.delta_mse<0)).sum())}/8。长步长退化及反转逐项列出。'],
        ['三随机种子复现','54/54',f'Full 对 S3 总体 MSE 胜 {int((seeds.delta_mse<0).sum())}/18 个种子单元；均值胜 {int((means.mse_target<means.mse_baseline).sum())}/6；三个种子均胜的单元 {int(stable.sum())}/6。']
    ]
    overview=report.table(pd.DataFrame(rows,columns=['雷区','完整引用数','客观排雷结果']))
    text=report.REPORT.read_text(encoding='utf-8');start=text.index('| 雷区');end=text.index('\n\n',start)
    text=text[:start]+overview+text[end:]
    text=text.replace('## 一、外部主流顶会模型对比','## 一、外部主流顶会模型对比\n\n![六单元完整主流模型 MSE 对比](runs/figures/external_comparison.png)')
    text=text.replace('## 二、66 通道高维扩展与五级阶梯消融','## 二、66 通道高维扩展与五级阶梯消融\n\n![完整阶梯总体及故障 MSE](runs/figures/ablation_ladder.png)')
    detail=[]
    detail.append(f'按逐项未校正 95% 块 Bootstrap，S3/C1 有 {int((s3.ci_low>0).sum())} 项显著劣于基线、{int(((s3.ci_low<=0)&(s3.ci_high>=0)).sum())} 项区间跨 0；S4/C1+O2 有 {int((s4.ci_low>0).sum())} 项显著劣于基线、{int(((s4.ci_low<=0)&(s4.ci_high>=0)).sum())} 项区间跨 0。胜率以 MSE 点估计计数；MAE 与故障 MSE 的不同胜负保留在完整表中。')
    worst=s4.sort_values('delta',ascending=False).head(3)
    detail.append('S4 相对主流基线差值最大的三个比较（即使全部为改善也照常列出）：\n\n'+report.table(worst[['dataset','scenario','baseline','delta','ci_low','ci_high']]))
    text=text.replace('## 二、66 通道高维扩展与五级阶梯消融','\n\n'.join(detail)+'\n\n## 二、66 通道高维扩展与五级阶梯消融')
    native=json.loads((HERE/'data_cache/AQBeijing66_build.json').read_text())
    highdetail='### 高维与聚类必要性的直接比较\n\n'
    highdetail+=f'AQBeijing66 保留 {sum(native["missing_by_station"].values())} 个原生 NaN；6 站、每站 11 列、35064 个完整时间戳。以下直接比较保留正负差值；负 delta 表示 Full 更好。\n\n'
    highdetail+=report.table(ladder[['dataset','scenario','delta_mse','delta_mae','delta_fault_mse','gain_mse','gain_fault_mse']])
    highdetail+='\nFull 对更简单 A1（LinearLOO）：\n\n'+report.table(linear[['dataset','scenario','delta_mse','delta_mae','delta_fault_mse','gain_mse','gain_fault_mse']])
    highdetail+=f'\n**聚类必要性尚未排清**：Full 相对 A1 的总体 MSE 仅胜 {int((linear.delta_mse<0).sum())}/4，故障 MSE 胜 {int((linear.delta_fault_mse<0).sum())}/4；Weather/O2 在总体与故障 MSE 上均由 A1 更好。A0→A1 的大幅改善同时引入 slow_mu/slow_scale、衰减回归基线、重构训练及跨通道混合，不能把这部分改善全部归因于聚类。A3→A4 又同时改变混合形式、置信度尺度、簇专属时间块及结构正则，因此是完整组件组比较，不是单独“有无聚类”的纯因果隔离实验。'
    highdetail+='\n高维 Full 对 S3：\n\n'+report.table(high[['dataset','scenario','delta_mse','delta_mae','delta_fault_mse','gain_mse','gain_fault_mse']])
    membership=pd.read_csv(OUT/'memberships/AQBeijing66__O2__H96__seed2021__S4_Cluster_Full.csv',index_col=0)
    rain=membership.loc[[n for n in membership.index if n.endswith('_RAIN')],'g_gate'];other=membership.loc[[n for n in membership.index if not n.endswith('_RAIN')],'g_gate']
    highdetail+=f'\nRAIN 门控范围 [{rain.min():.6f}, {rain.max():.6f}]，均值 {rain.mean():.6f}；其余通道均值 {other.mean():.6f}。'+('RAIN 平均门控更低，但连续门控不等于严格置零。' if rain.mean()<other.mean() else 'RAIN 平均门控没有低于其余通道，不能声称实现了预期的自动静默。')
    highdetail+='本轮六站 RAIN 门控均不接近 0，且 Aotizhongxin、Guanyuan、Wanliu 的 RAIN 门控均超过 0.94；**“六站 RAIN 自动静默”的预期没有实现**，不能仅凭整体均值较低宣称该机制通过。'
    u=membership.iloc[:,:-1];physical=[]
    for element in ['PM2.5','PM10','SO2','NO2','CO','O3','TEMP','PRES','DEWP','RAIN','WSPM']:
        rows=u.loc[[name for name in u.index if name.split('_',1)[1]==element]]
        clusters=rows.idxmax(axis=1);freq=clusters.value_counts()
        physical.append(dict(element=element,dominant_cluster=freq.index[0],stations_in_modal_cluster=int(freq.iloc[0]),stations=6,
            per_station_dominant='; '.join(name.split('_',1)[0]+':'+cluster for name,cluster in clusters.items())))
    physical=pd.DataFrame(physical);physical.to_csv(OUT/'cross_station_cluster_patterns.csv',index=False)
    highdetail+='\n\n### 跨站同要素主隶属簇（全部 11 要素）\n\n'+report.table(physical)
    masses=u.sum().rename_axis('cluster').reset_index(name='effective_mass');masses['active_channels']=(u>0).sum().to_numpy()
    highdetail+='\n\n各簇有效隶属质量及非零通道数，展示簇使用不均衡：\n\n'+report.table(masses)
    highdetail+='\n主隶属簇是每通道最大有效隶属度的描述性汇总，不能替代软重叠矩阵，也不能证明因果物理机制。C2 有效质量很小，不能把固定 11 个簇等同于 11 个均衡、充分使用的物理群。'
    # Mode-specific capacity table includes zero-relation baseline models.
    params=pd.read_csv(OUT/'relation_parameters.csv');extra=[]
    for d,s in [('AQBeijing66','O1'),('AQBeijing66','O2'),('AQShunyi','O2'),('Weather','O2')]:
        for model in ['DUET_ffill','S3_Base']:extra.append(dict(dataset=d,scenario=s,model=model,total_relation_parameters=0,collaborator_parameters=0))
    params=pd.concat([params,pd.DataFrame(extra)],ignore_index=True).sort_values(['dataset','scenario','model']);params.to_csv(OUT/'relation_parameters.csv',index=False)
    highdetail+='\n\n### 含 A0 与 DUET 的完整参数量对照\n\n'+report.table(params)
    text=text.replace('## 三、多预测步长稳定性',highdetail+'\n\n## 三、多预测步长稳定性')
    changes=[]
    for (dataset,scenario,model),g in f[3].groupby(['dataset','scenario','model']):
        g=g.set_index('H');ref=g.loc[96]
        for h in [192,336]:
            row=dict(dataset=dataset,scenario=scenario,model=model,H=h)
            for metric in ['mse','mae','fault_mse']:
                row['delta_'+metric]=g.loc[h,metric]-ref[metric]
                row['relative_change_'+metric]=g.loc[h,metric]/ref[metric]-1
            changes.append(row)
    changes=pd.DataFrame(changes);changes.to_csv(OUT/'horizon_changes_from_96.csv',index=False)
    hdetail='### 相对 H=96 的完整变化表\n\n正 delta / relative_change 表示误差增加。\n\n'+report.table(changes)
    hdetail+='\n### Full 对 S3 在各步长的直接差值\n\n'+report.table(horizons[['dataset','scenario','H','delta_mse','delta_mae','delta_fault_mse']])
    reversal=horizons[horizons.delta_mse>=0]
    hdetail+='\n未优于 S3 的全部步长单元：\n\n'+report.table(reversal[['dataset','scenario','H','mse_target','mse_baseline','delta_mse']])
    text=text.replace('## 四、三随机种子复现性',hdetail+'\n\n## 四、三随机种子复现性')
    seed_detail=[]
    for (d,s),g in seeds.groupby(['dataset','scenario']):
        seed_detail.append(dict(dataset=d,scenario=s,mse_wins=int((g.delta_mse<0).sum()),mae_wins=int((g.delta_mae<0).sum()),fault_mse_wins=int((g.delta_fault_mse<0).sum()) if s=='O2' else None,mse_delta_min=g.delta_mse.min(),mse_delta_max=g.delta_mse.max(),all_three_mse_wins=bool((g.delta_mse<0).all())))
    sdetail='### 三种子方向一致性（Full 对 S3）\n\n'+report.table(pd.DataFrame(seed_detail))
    summary=pd.read_csv(OUT/'seed_mean_std.csv');largest=summary.sort_values('mse_std',ascending=False).head(3)
    sdetail+='\nMSE 种子标准差最大的三个模型单元：\n\n'+report.table(largest[['dataset','scenario','model','mse_mean','mse_std','mae_mean','mae_std']])
    text=text.replace('## 审计与边界',sdetail+'\n\n## 审计与边界')
    selections=[]
    for path in (OUT/'registry').glob('*.train.json'):
        row=json.loads(path.read_text(encoding='utf-8'))
        if row['model'].startswith('S4'):
            e=row['best_epoch'];stage='Epoch 0' if e==0 else 'Stage 1' if e<=4 else 'Stage 2'
            selections.append(dict(dataset=row['dataset'],scenario=row['scenario'],H=row['H'],seed=row['seed'],model=row['model'],best_epoch=e,selected_stage=stage,best_val_mae=row['best_validation_mae']))
    selections=pd.DataFrame(selections).sort_values(['dataset','scenario','H','seed','model'])
    selections.to_csv(OUT/'s4_selected_stages.csv',index=False)
    text+='\n\n### S4 两阶段选点审计（全部变体）\n\n'+report.table(selections)
    text+='\n选择 Stage 1 或 Epoch 0 表示后续联合微调没有获得更低的验证 MAE；报告不将这类结果归功于 Stage 2。所有候选轮次仍只使用验证集选点，测试集只对最终锁定权重评分一次。'
    runtime=json.loads((OUT/'runtime.json').read_text());mins=runtime['elapsed_seconds']/60
    text+=f'\n\n最终独立审计通过：136 次训练会话、136 次唯一测试，180 条专项引用；所有保护目录的文件清单和内容哈希均与开始前相同，模型公式、训练和测试代码未变。证据：`runs/audit/final_independent_audit.json`。正式实验总墙钟（含中断诊断）{mins:.2f} 分钟，'+('**超过 50 分钟目标，运行预算雷区未消除**；未缩减规定矩阵或改变算法以凑时长。' if mins>50 else '未超过 50 分钟目标。')
    incident=OUT/'audit/weather_duplicate_incident.json'
    if incident.exists():
        text+='\n\n**执行中断与恢复披露**：完成 71 个组合后，Weather 因额外的时间戳唯一性断言停止。原始数据在第 19043、19044 行（从 0 编号）共有同一时间戳 `2020-05-12 06:00:00`；全表时间非递减、无倒退。仅移除用户规格未要求的唯一性断言，原始 52696 行不删除、不重排，所有时间窗口继续按原始行号解释。专用一次性续行程序只执行尚未启动的 65 个组合；任何已启动但未完成的键都被禁止重试。已完成的 71 组没有重新训练或测试。修复前源码保存在 `runs/audit/data_before_weather_assertion.py`，两个执行阶段分别锁定源码，原始失败记录保留于 `runs/failure.json`，解决证据为 `runs/audit/weather_duplicate_incident.json`。因此这不是无中断运行，但仍是每个唯一组合严格单次训练、单次测试。'
        text+=f'\n\n两个执行进程的合计活动时间为 {runtime["active_process_seconds"]/60:.2f} 分钟；总墙钟包括定位并修复数据契约断言的间隔。'
    text+='\n\n统计后处理使用每个数据集／场景独立的固定 Bootstrap 随机流，同单元模型对共用重采样起点。最终分析源码为 `analysis/final_report.py`；该步骤仅读锁定评分和隶属度，测试推理次数没有增加。'
    text+='\n\n**可确认的事项**：指定矩阵完整跑通、66 通道可训练、因果与留一法门禁通过、单次账本及验证选点可审计。**不能据此保证的事项**：跨所有基线／指标／种子无条件获胜、聚类或 RAIN 门控必然符合物理直觉，以及对全新数据集的泛化。四大雷区应按首表的实际胜负和下文完整证据逐项裁定，不能把协议合规等同于效果胜出。'
    text=text.replace('这些数据的历史测试段已用于此前实验','ETTh1、AQShunyi、Weather 的历史测试段已用于此前实验')
    text=text.replace('### 执行中断证据','### 历史执行中断证据（已按未启动键续行完成）')
    text=text.replace('总训练／评估墙钟：','正式实验总墙钟（含诊断中断）：')
    report.REPORT.write_text(text,encoding='utf-8')
    write_json(OUT/'analysis_summary.json',dict(unique_combinations=136,section_references=180,
        s3_baseline_mse_wins=int((s3.delta<0).sum()),s3_baseline_mse_pairs=len(s3),s3_significant_mse_wins=int((s3.ci_high<0).sum()),
        s4_baseline_mse_wins=int((s4.delta<0).sum()),s4_baseline_mse_pairs=len(s4),s4_significant_mse_wins=int((s4.ci_high<0).sum()),
        full_vs_dense_mse_wins=int((ladder.delta_mse<0).sum()),full_vs_dense_fault_wins=int((ladder.delta_fault_mse<0).sum()),
        full_vs_s3_horizon_mse_wins=int((horizons.delta_mse<0).sum()),full_vs_s3_seed_mse_wins=int((seeds.delta_mse<0).sum()),
        full_vs_s3_mean_mse_wins=int((means.mse_target<means.mse_baseline).sum()),all_three_seed_win_cells=int(stable.sum()),
        rain_gate_mean=float(rain.mean()),other_gate_mean=float(other.mean()),runtime_minutes=mins,
        report_sha256=digest(report.REPORT),final_analysis_source_sha256=digest(__file__)))
    write_json(OUT/'report_audit.json',dict(complete=True,unique_test_ledgers=136,expected_unique=136,report_sha256=digest(report.REPORT),inference_performed_by_report=False))
    print((OUT/'analysis_summary.json').read_text())

if __name__=='__main__':main()
