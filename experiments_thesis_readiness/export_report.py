"""Reporting only: reads locked score ledgers; never imports or invokes models."""
from pathlib import Path
import json,math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from registry import HERE,OUT,matrix,digest,write_json
REPORT=HERE/'大论文前置四大雷区排雷报告.md'
BASELINES=['DLinear','PatchTST','iTransformer','Crossformer','DUET_ffill']

def table(frame):
    if frame.empty:return '暂无已锁定结果。\n'
    def fmt(v):
        if v is None or (isinstance(v,(float,np.floating)) and not np.isfinite(v)):return '—'
        if isinstance(v,(float,np.floating)):return f'{v:.6f}'
        return str(v).replace('|','\\|')
    return '| '+' | '.join(map(str,frame.columns))+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))+'\n'

def block_draw(a,block,rng,reps=2000):
    # Circular moving blocks; same indices apply to both models' sufficient stats.
    n=len(a);block=min(block,n);chunks=math.ceil(n/block)
    out=np.empty((reps,a.shape[1]))
    for r in range(reps):
        starts=rng.integers(0,n,chunks);idx=((starts[:,None]+np.arange(block))%n).ravel()[:n]
        out[r]=a[idx].sum(0)
    return out

def pair_bootstrap(target,base,metric):
    a=pd.read_csv(OUT/'scores'/f'{target.key}.csv');b=pd.read_csv(OUT/'scores'/f'{base.key}.csv')
    assert np.array_equal(a.origin,b.origin)
    num,den=('fault_se','fault_count') if metric=='fault_mse' else ('se','count') if metric=='mse' else ('ae','count')
    values=np.stack([a[num],a[den],b[num],b[den]],1)
    block=math.ceil(384/(8 if target.dataset in ('Weather','AQBeijing66') else 4))
    draws=block_draw(values,block,np.random.default_rng(8701))
    valid=(draws[:,1]>0)&(draws[:,3]>0)
    if not valid.any():return dict(delta=None,ci_low=None,ci_high=None,p_two_sided=None,significant=False),np.full(2000,np.nan)
    diff=draws[valid,0]/draws[valid,1]-draws[valid,2]/draws[valid,3]
    point=values[:,0].sum()/values[:,1].sum()-values[:,2].sum()/values[:,3].sum()
    lo,hi=np.quantile(diff,[.025,.975]);p=min(1.,2*min((np.sum(diff<=0)+1)/(len(diff)+1),(np.sum(diff>=0)+1)/(len(diff)+1)))
    rel=np.full(2000,np.nan);rel[valid]=1-(draws[valid,0]/draws[valid,1])/(draws[valid,2]/draws[valid,3])
    return dict(delta=point,ci_low=lo,ci_high=hi,p_two_sided=p,significant=bool(lo>0 or hi<0)),rel

def figures(metrics):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9})
    if metrics.empty:return
    # All outcomes are shown, without choosing favorable cells.
    frame=metrics[(metrics.H.isin([96,192,336]))&(metrics.seed==2021)&metrics.dataset.isin(['ETTh1','AQShunyi'])&metrics.model.isin(['DUET_ffill','PatchTST','iTransformer','S3_Base','S4_Cluster_Full'])]
    fig,axes=plt.subplots(2,2,figsize=(11,7),constrained_layout=True)
    for ax,(d,s) in zip(axes.flat,[(d,s) for d in ['ETTh1','AQShunyi'] for s in ['C1','O2']]):
        for model,group in frame[(frame.dataset==d)&(frame.scenario==s)].groupby('model'):
            group=group.sort_values('H');ax.plot(group.H,group.mse,'o-',label=model)
        ax.set(title=f'{d} / {s}',xlabel='Forecast horizon',ylabel='MSE');ax.set_xticks([96,192,336]);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.savefig(OUT/'figures/horizon_stability.png',dpi=180);plt.close(fig)
    path=OUT/'memberships/AQBeijing66__O2__H96__seed2021__S4_Cluster_Full.csv'
    if path.exists():
        df=pd.read_csv(path,index_col=0);fig,axes=plt.subplots(1,2,figsize=(11,18),gridspec_kw={'width_ratios':[11,1]},constrained_layout=True)
        im=axes[0].imshow(df.iloc[:,:-1],aspect='auto',vmin=0,vmax=1,cmap='viridis');axes[0].set_yticks(range(66),df.index,fontsize=7)
        axes[0].set_xticks(range(11),[f'C{i+1}' for i in range(11)]);axes[0].set_title('AQBeijing66 / O2: effective memberships')
        axes[1].imshow(df[['g_gate']],aspect='auto',vmin=0,vmax=1,cmap='viridis');axes[1].set_xticks([0],['gate']);axes[1].set_yticks([])
        for y in np.arange(10.5,66,11):
            for ax in axes:ax.axhline(y,color='white',lw=.7)
        fig.colorbar(im,ax=axes,fraction=.02);fig.savefig(OUT/'figures/AQBeijing66_O2_memberships_gates.png',dpi=180);plt.close(fig)
    seeds=metrics[(metrics.H==96)&metrics.model.isin(['DUET_ffill','S3_Base','S4_Cluster_Full'])&metrics.dataset.isin(['ETTh1','AQShunyi','Weather'])]
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    for ax,(s,d) in zip(axes.flat,[(s,d) for s in ['C1','O2'] for d in ['ETTh1','AQShunyi','Weather']]):
        for m,g in seeds[(seeds.dataset==d)&(seeds.scenario==s)].groupby('model'):
            g=g.sort_values('seed');ax.plot(g.seed,g.mse,'o-',label=m)
        ax.set(title=f'{d} / {s}',ylabel='MSE');ax.set_xticks([2021,2022,2023]);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.savefig(OUT/'figures/seed_variation.png',dpi=180);plt.close(fig)

def main():
    tasks=matrix();records=[]
    for tag,job in tasks.items():
        p=OUT/'registry'/f'{tag}.test.json'
        if not p.exists():continue
        ledger=json.loads(p.read_text(encoding='utf-8'))
        if ledger['status']!='complete':continue
        assert ledger['test_passes']==1 and ledger['train_count']==1
        assert digest(OUT/'scores'/f'{tag}.csv')==ledger['score_sha256']
        records.append(ledger['metrics'])
    metrics=pd.DataFrame(records);complete=len(records)==136
    if not metrics.empty:metrics.to_csv(OUT/'metrics.csv',index=False)
    frames={i:metrics[metrics.key.isin([k for k,j in tasks.items() if i in j['sections']])].copy() if len(metrics) else pd.DataFrame() for i in range(1,5)}
    for i,f in frames.items():f.to_csv(OUT/f'specialty_{i}_full.csv',index=False)
    gates=json.loads((HERE/'gate_results.json').read_text(encoding='utf-8'))
    runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8')) if (OUT/'runtime.json').exists() else {}
    comparisons=[];wins=[];draw_groups={}
    if not frames[1].empty:
        f=frames[1]
        for target_name,scenario in [('S3_Base','C1'),('S4_Cluster_Full','C1'),('S4_Cluster_Full','O2')]:
            for base_name in BASELINES:
                for metric in ['mse','mae']+(['fault_mse'] if scenario=='O2' else []):
                    diffs=[];rel_draws=[]
                    for target in f[(f.model==target_name)&(f.scenario==scenario)].itertuples():
                        bases=f[(f.dataset==target.dataset)&(f.scenario==scenario)&(f.model==base_name)]
                        if bases.empty:continue
                        base=next(bases.itertuples());stats,draws=pair_bootstrap(target,base,metric)
                        comparisons.append(dict(dataset=target.dataset,scenario=scenario,target=target_name,baseline=base_name,metric=metric,**stats))
                        diffs.append(stats['delta']);rel_draws.append(draws)
                    if diffs:
                        aggregate=np.nanmean(np.stack(rel_draws),axis=0);lo,hi=np.nanquantile(aggregate,[.025,.975])
                        wins.append(dict(target=target_name,scenario=scenario,baseline=base_name,metric=metric,wins=sum(d<0 for d in diffs),ties=sum(d==0 for d in diffs),cells=len(diffs),win_rate=sum(d<0 for d in diffs)/len(diffs),aggregate_relative_gain_ci_low=lo,aggregate_relative_gain_ci_high=hi))
    comparisons=pd.DataFrame(comparisons);wins=pd.DataFrame(wins)
    comparisons.to_csv(OUT/'paired_block_bootstrap.csv',index=False);wins.to_csv(OUT/'win_rates.csv',index=False)
    seed_summary=pd.DataFrame()
    if not frames[4].empty:
        seed_summary=frames[4].groupby(['dataset','scenario','model'])[['mse','mae','fault_mse']].agg(['mean','std','count'])
        seed_summary.columns=['_'.join(c) for c in seed_summary.columns];seed_summary=seed_summary.reset_index();seed_summary.to_csv(OUT/'seed_mean_std.csv',index=False)
    relation=[]
    for p in (OUT/'audit').glob('*.relations.json'):
        j=json.loads(p.read_text(encoding='utf-8'))
        if j['H']==96 and j['seed']==2021:relation.append({k:j[k] for k in ['dataset','scenario','model','total_relation_parameters','collaborator_parameters']})
    relation=pd.DataFrame(relation);relation.to_csv(OUT/'relation_parameters.csv',index=False)
    figures(metrics)
    def result1():
        f=wins[(wins.target=='S4_Cluster_Full')&(wins.metric=='mse')] if len(wins) else pd.DataFrame()
        return f'S4 总体 MSE 成对胜 {int(f.wins.sum())}/{int(f.cells.sum())}；逐项显著性及不利结果见下表。' if len(f) else '尚无有效结论。'
    overview=pd.DataFrame([
        ['外部主流对比',f'{len(frames[1])}/42',result1()],
        ['66 通道扩展及阶梯消融',f'{len(frames[2])}/24','高维门禁通过；须依据完整阶梯差值判断增益，不能以可运行替代有效性。' if gates['all_passed'] else '门禁未通过。'],
        ['多步长稳定性',f'{len(frames[3])}/60','完整保留各 H 指标与变化；不同 H 的合法起点数不同。'],
        ['多随机种子复现',f'{len(frames[4])}/54','三个独立损坏流与初始化，报告样本标准差（ddof=1），仅 3 种子。']
    ],columns=['雷区','完成组合／专项引用数','客观裁定'])
    text=['# 大论文前置四大雷区排雷报告\n',table(overview),
        f'本轮独立唯一组合完成 **{len(records)}/136**；四专项合计引用 180 条，重复引用只读取锁定账本。'+('本轮全部执行完成。' if complete else '**实验未完成，不作排雷通过结论。**'),
        f'门禁 all_passed={gates["all_passed"]}；algorithm_specification_compliance={gates["algorithm_specification_compliance"]}（含用户明确授权的 Crossformer output_attention=False 补全）。实际共 10 类模型，原请求的“9 类”为计数笔误。',
        f'总训练／评估墙钟：{runtime.get("elapsed_seconds",float("nan"))/60:.2f} 分钟。35–50 分钟为原目标，超时必须如实记录，不通过缩短轮数、降低宽度或减少窗口凑时长。',
        '所有指标在训练段均值／标准差规范化空间计算。原生 NaN 标签不参与损失及评分。切分 7:1:2；所有窗口输入 < 起点，预测标签完整落在所属切分。C1：30% 随机丢包、8% ±4 标准化单位脉冲；O1：48–144 步持久断连（目标率 .22）；O2：96–240 步持久断连（目标率 .28）；O1/O2 另有 5% 丢包、2% 脉冲。损坏流沿用 v2 场景定义。fault_mse 取预测起点前一步仍处于人为持久断连且实际缺测连续至少 24 步的通道，在预测窗内有限标签上评分；原生缺失单独不算人为故障。',
        '训练一次指一个唯一组合的一次训练会话，S4 包含规定的两阶段；Epoch 0 纳入最小 val_mae 竞争，严格小于才替换，因此并列保留最早检查点。所有 DUET 系测试均逐起点 B=1、固定 fork_rng(seed)。外部模型经合成数据门禁后批量推理。测试令牌在首次推理前独占创建，失败令牌也不可重用。测试后报告、Bootstrap、热力图仅使用保存的充分统计量或训练选定隶属度，不再运行测试推理。',
        '这些数据的历史测试段已用于此前实验，本轮单次账本不等于全新未见过的确认集。块 Bootstrap 为 2000 次、循环连续块长度 384 时间步（按 test_stride 折算），配对共享起点。差值为目标模型减基线，负值有利；95% 区间不跨 0 为逐项显著，p 值为双侧符号尾概率加一修正。未做多重比较校正，不能视为家族错误率受控结论。聚合区间对数据集等权相对 MSE/MAE 改善取均值。',
        '\n## 一、外部主流顶会模型对比\n',table(frames[1][['dataset','scenario','model','mse','mae','fault_mse']] if len(frames[1]) else frames[1]),
        '### 相对全部五个基线的胜率与聚合块 Bootstrap 区间\n',table(wins),
        '### 全部单元成对块 Bootstrap（未删减）\n',table(comparisons),
        '\n## 二、66 通道高维扩展与五级阶梯消融\n',
        'A0=S3_Base，A1=S4_LinearLOO_NoCluster，A2=S4_Dense_NoGate，A3=S4_Dense_Gated，A4=S4_Cluster_Full。DUET_ffill 作为额外参照。',
        table(frames[2][['dataset','scenario','model','mse','mae','fault_mse']] if len(frames[2]) else frames[2])]
    ladder=[]
    order=['S3_Base','S4_LinearLOO_NoCluster','S4_Dense_NoGate','S4_Dense_Gated','S4_Cluster_Full']
    if len(frames[2]):
        for (d,s),g in frames[2].groupby(['dataset','scenario']):
            g=g.set_index('model')
            for a,b in zip(order,order[1:]):
                if a in g.index and b in g.index:ladder.append(dict(dataset=d,scenario=s,step=a+' → '+b,**{'delta_'+m:g.loc[b,m]-g.loc[a,m] for m in ['mse','mae','fault_mse']}))
    text+=['### 相邻阶梯差值（负值为改善）\n',table(pd.DataFrame(ladder)),'### 关系图参数量\n',table(relation),
        '关系参数只计 W_lin / A / gamma / E / P；A1/A2 的 N×N 参数包含被 offdiag 掩掉的对角；collaborator_parameters 另含编码、解码、时间块与平滑门控，二者不能混为一谈。']
    membership=OUT/'memberships/AQBeijing66__O2__H96__seed2021__S4_Cluster_Full.csv'
    if membership.exists():
        mf=pd.read_csv(membership,index_col=0);u=mf.iloc[:,:-1].to_numpy();names=list(mf.index);same=[];different=[]
        for i in range(66):
            for j in range(i):
                si,ci=names[i].split('_',1);sj,cj=names[j].split('_',1)
                if si==sj:continue
                (same if ci==cj else different).append(float(u[i]@u[j]))
        rain=mf.loc[[n for n in names if n.endswith('_RAIN')],['g_gate']].reset_index(names='channel')
        text+=['![66×11 有效隶属度及门控](runs/figures/AQBeijing66_O2_memberships_gates.png)',
            f'跨站同要素平均有效隶属度内积={np.mean(same):.6f}，跨站不同要素={np.mean(different):.6f}。该比较仅描述学得结构，不是预注册物理有效性显著性检验；同类污染物未必同簇、RAIN 未必静默，均按实测值展示。',table(rain),f'六站 RAIN 平均门控={rain.g_gate.mean():.6f}，其余通道平均门控={mf.loc[[n for n in names if not n.endswith("_RAIN")],"g_gate"].mean():.6f}。']
    text+=['\n## 三、多预测步长稳定性\n',table(frames[3][['dataset','scenario','H','model','mse','mae','fault_mse','origins']] if len(frames[3]) else frames[3]),
        '![多预测步长 MSE](runs/figures/horizon_stability.png)','H=96 直接引用专项一账本；H 改变时合法起点上界也改变，曲线包含预测距离与起点覆盖变化，不能将全部变化仅归因于远期预测能力。',
        '\n## 四、三随机种子复现性\n',table(frames[4][['dataset','scenario','seed','model','mse','mae','fault_mse']] if len(frames[4]) else frames[4]),
        '### Mean ± Std（同时提供数值列）\n']
    if len(seed_summary):
        display=seed_summary[['dataset','scenario','model']].copy()
        for m in ['mse','mae','fault_mse']:display[m+' Mean ± Std']=[f'{a:.6f} ± {b:.6f}' if np.isfinite(a) else '—' for a,b in zip(seed_summary[m+'_mean'],seed_summary[m+'_std'])]
        text+=[table(display),table(seed_summary)]
    text+=['![三种子逐项结果](runs/figures/seed_variation.png)',
        '只有 3 个种子，标准差本身估计不稳定；不同种子同时改变损坏流和初始化，因此不能把方差全部归因于优化器。H=96、seed=2021 在所有专项中为同一条账本。',
        '\n## 审计与边界\n',
        '门禁证据：`../experiments_thesis_readiness/gate_results.json`；精确参数补全：`specification_amendment.json`；唯一组合矩阵：`runs/matrix.json`；训练选点及测试令牌：`runs/registry/`；逐起点评分：`runs/scores/`；训练过程：`runs/epochs.jsonl`；源文件锁定：`runs/audit/source_lock.json`；保护目录哈希：`protected_before.json` 及 `runs/audit/protected_final.json`。',
        '本报告不把单次实验称为“稳操胜券”。能否消除各雷区，须同时检查总体与故障通道胜负、区间、长步长退化和种子离散度；负增益、跨零区间及任何异常均保留。']
    if (OUT/'failure.json').exists():text+=['### 执行中断证据\n','```json\n'+(OUT/'failure.json').read_text(encoding='utf-8')+'\n```']
    REPORT.write_text('\n\n'.join(text),encoding='utf-8')
    write_json(OUT/'report_audit.json',dict(complete=complete,unique_test_ledgers=len(records),expected_unique=136,report_sha256=digest(REPORT)))

if __name__=='__main__':main()
