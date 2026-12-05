"""Read-only model-free analysis of immutable score ledgers."""
import json,math,hashlib,time
import numpy as np
import pandas as pd
from registry import HERE,OUT,key,matrix,digest,write_json
METRICS={'mse':('se','count'),'mae':('ae','count'),'fault_mse':('fault_se','fault_count'),'healthy_mse':('healthy_se','healthy_count'),'reconstruction_mse':('rec_se','rec_count')}
def interval(draws,point):
    valid=np.asarray(draws);valid=valid[np.isfinite(valid)]
    if len(valid)!=2000:return dict(gain=point if np.isfinite(point) else None,ci_low=None,ci_high=None,p=None,valid_replicates=len(valid))
    lo,hi=np.quantile(valid,[.025,.975]);p=min(1.,2*min((np.sum(valid<=0)+1)/2001,(np.sum(valid>=0)+1)/2001))
    return dict(gain=float(point),ci_low=float(lo),ci_high=float(hi),p=float(p),valid_replicates=2000)
def station_components(u):
    # Input order is station-major, eleven features per station.
    g=u.reshape(6,11,-1);dot=np.einsum('sik,tjk->stij',g,g)
    same=np.diagonal(dot,axis1=2,axis2=3).mean(-1)
    different=(dot.sum((2,3))-np.diagonal(dot,axis1=2,axis2=3).sum(-1))/110
    return same-different
def weighted_station_margin(components,counts):
    weights=np.outer(counts,counts).astype(float);np.fill_diagonal(weights,0.)
    den=weights.sum()
    return float((weights*components).sum()/den) if den>0 else float('nan')
def physical_draws(u,v,seed=2021,reps=2000):
    delta=station_components(u)-station_components(v);rng=np.random.default_rng(seed);out=[];invalid=0
    while len(out)<reps:
        counts=np.bincount(rng.integers(0,6,6),minlength=6)
        value=weighted_station_margin(delta,counts)
        if not np.isfinite(value):invalid+=1;continue
        out.append(value)
    return np.array(out),invalid
def indices(n,stride,dataset,scenario):
    seed=int(hashlib.sha256(f'2021|{dataset}|{scenario}'.encode()).hexdigest()[:8],16)
    rng=np.random.default_rng(seed);block=min(n,math.ceil(384/stride));chunks=math.ceil(n/block)
    starts=rng.integers(0,n,(2000,chunks));idx=((starts[:,:,None]+np.arange(block))%n).reshape(2000,-1)[:,:n]
    return idx.astype(np.int32)
def holm(rows):
    for family in sorted({r['family'] for r in rows}):
        group=[r for r in rows if r['family']==family and r.get('p') is not None]
        group.sort(key=lambda r:r['p']);running=0.
        for i,r in enumerate(group):
            running=max(running,min(1.,r['p']*(len(group)-i)));r['p_holm']=running
            r['significant_positive']=bool(running<.05 and r.get('ci_low') is not None and r['ci_low']>0)
    for r in rows:r.setdefault('p_holm',None);r.setdefault('significant_positive',False)
def table(df):
    if df.empty:return '暂无已锁定结果。\n'
    def fmt(x):
        if x is None or isinstance(x,(float,np.floating)) and not np.isfinite(x):return '—'
        if isinstance(x,(float,np.floating)):return f'{x:.6f}'
        return str(x).replace('|','／').replace('\n',' ')
    return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'
def main():
    analysis_start=time.time()
    tasks=matrix();records=[];scores={};selections={};failures=[]
    for tag,j in tasks.items():
        p=OUT/'registry'/f'{tag}.test.json'
        if p.exists():
            ledger=json.loads(p.read_text(encoding='utf-8'))
            if ledger.get('status')=='complete':
                assert ledger['test_passes']==ledger['train_count']==1
                sp=OUT/'scores'/f'{tag}.csv';assert digest(sp)==ledger['score_sha256']
                sel=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'))
                assert sel['checkpoint_sha256']==ledger['checkpoint_sha256']
                selections[tag]=sel;records.append({**sel,**ledger['metrics']});scores[tag]=pd.read_csv(sp)
        fp=OUT/'audit'/f'{tag}.failure.json'
        if fp.exists():failures.append(json.loads(fp.read_text(encoding='utf-8')))
    frame=pd.DataFrame(records);frame.to_csv(OUT/'metrics.csv',index=False)
    rows=[];draw_cache={};index_cache={};lookup={}
    def compare(family,d,s,target,base,metric):
        ta=key(d,s,target);ba=key(d,s,base)
        if ta not in scores or ba not in scores:return None
        a=scores[ta];b=scores[ba];assert np.array_equal(a.origin,b.origin)
        cache=(d,s)
        if cache not in index_cache:
            stride=int(a.origin.iloc[1]-a.origin.iloc[0]);index_cache[cache]=indices(len(a),stride,d,s)
            np.savez_compressed(OUT/'audit'/f'{d}__{s}.bootstrap_indices.npz',indices=index_cache[cache])
        num,den=METRICS[metric];idx=index_cache[cache]
        def sample(tag,df):
            ck=(tag,metric)
            if ck not in draw_cache:
                n=df[num].to_numpy();c=df[den].to_numpy();dd=c[idx].sum(1);nn=n[idx].sum(1)
                draw_cache[ck]=np.divide(nn,dd,out=np.full(2000,np.nan),where=dd>0)
            return draw_cache[ck]
        av=sample(ta,a);bv=sample(ba,b)
        gain=np.divide(bv-av,bv,out=np.full(2000,np.nan),where=bv>0)
        am=a[num].sum()/a[den].sum() if a[den].sum()>0 else np.nan
        bm=b[num].sum()/b[den].sum() if b[den].sum()>0 else np.nan
        point=1-am/bm if bm>0 else np.nan
        row=dict(family=family,dataset=d,scenario=s,target=target,baseline=base,metric=metric,level='cell',**interval(gain,point))
        rows.append(row);lookup[(family,d,s,base,metric)]=row
        return row,gain
    def series(family,cells,target,base,metrics,aggregate=True):
        for metric in metrics:
            found=[]
            for d,s in cells:
                r=compare(family,d,s,target,base,metric)
                if r is not None:found.append(r)
            if aggregate and len(found)==len(cells) and found:
                dd=np.stack([r[1] for r in found]).mean(0)
                points=[r[0]['gain'] for r in found];point=np.mean(points) if all(v is not None for v in points) else np.nan
                row=dict(family=family,dataset='ALL',scenario=cells[0][1],target=target,baseline=base,metric=metric,level='aggregate',
                    cells=len(cells),wins=sum(r[0]['gain'] is not None and r[0]['gain']>0 for r in found),**interval(dd,point))
                rows.append(row);lookup[(family,'ALL',cells[0][1],base,metric)]=row
    a1=[(d,'O2') for d in ['AQShunyi','Weather','AQBeijing66','AQBeijing_Heldout66']]
    a2=a1[1:];a3=[(d,'C1') for d in ['ETTh1','AQShunyi','Weather']]
    for base in ['S3_Base','B2_DUET_MaskAug','B3_Impute_Linear_DUET','B3_Impute_CrossRidge_DUET','ChannelTokenFormer']:
        cells=a1
        if base=='ChannelTokenFormer':
            # Only protocol-allowed skips remove a CTF comparison cell.
            skipped={x['dataset'] for x in failures if x['model']==base and x['status'].startswith('skipped')}
            cells=[c for c in a1 if c[0] not in skipped]
        series('A1',cells,'S4_Cluster_Full',base,['mse','mae','fault_mse','healthy_mse'])
    for base in ['A0_SlowBase_Only','A1_LinearLOO','A2_Dense_Exact','A3_LowRank_PlusConv','A4_Cluster_Hard','A5_Cluster_Random']:
        series('A2',a2,'S4_Cluster_Full',base,['mse','mae','fault_mse','healthy_mse'])
    for target in ['S3_ClipOnly','S3_AlignOnly','S3_Base']:
        series('A3_'+target,a3,target,'B1_DUET_ffill',['mse','mae'])
    # Keep A3 hypotheses in one correction family, with target in lookup keys for verdicts.
    for r in rows:
        if r['family'].startswith('A3_'):r['family']='A3'
    for base in ['S3_Base','B2_DUET_MaskAug','B3_Impute_CrossRidge_DUET']:
        series('A4',[('AQBeijing_Heldout66','RealBlock')],'S4_Cluster_Full',base,list(METRICS),aggregate=False)
    physical=[];rain=[];mass=[];overlaps=[];phys_lookup={}
    for d in ['AQBeijing66','AQBeijing_Heldout66']:
        members={}
        for model in ['S4_Cluster_Full','A4_Cluster_Hard','A5_Cluster_Random']:
            tag=key(d,'O2',model);p=OUT/'memberships'/f'{tag}.csv'
            if tag not in selections or not p.exists():continue
            df=pd.read_csv(p,index_col=0);u=df.iloc[:,:-1].to_numpy();members[model]=u
            margin=weighted_station_margin(station_components(u),np.ones(6))
            physical.append(dict(dataset=d,model=model,coupling_margin=margin))
            for channel,value in df['g_gate'].items():
                if channel.endswith('_RAIN'):rain.append(dict(dataset=d,model=model,channel=channel,g_gate=value))
            for cluster,value in df.iloc[:,:-1].sum().items():mass.append(dict(dataset=d,model=model,cluster=cluster,effective_mass=value))
            for channel,row in df.iterrows():
                if channel.endswith(('_DEWP','_CO')):
                    shares=row.iloc[:-1]/max(row.g_gate,1e-20);top=shares.sort_values(ascending=False).head(3)
                    overlaps.append(dict(dataset=d,model=model,channel=channel,g_gate=row.g_gate,top_clusters='; '.join(f'{k}:{v:.4f}' for k,v in top.items())))
        if 'S4_Cluster_Full' in members:
            for base in ['A4_Cluster_Hard','A5_Cluster_Random']:
                if base not in members:continue
                u=members['S4_Cluster_Full'];v=members[base];draws,invalid=physical_draws(u,v)
                point=weighted_station_margin(station_components(u)-station_components(v),np.ones(6))
                row=dict(family='A2',dataset=d,scenario='O2',target='S4_Cluster_Full',baseline=base,metric='coupling_margin',level='physical',invalid_redraws=invalid,**interval(draws,point))
                rows.append(row);phys_lookup[(d,base)]=row
    holm(rows);comparisons=pd.DataFrame(rows);comparisons.to_csv(OUT/'paired_bootstrap_holm.csv',index=False)
    for name,data in [('physical_margins',physical),('rain_gates',rain),('cluster_mass',mass),('boundary_overlaps',overlaps)]:pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)
    def get(fam,base,metric,d='ALL',s='O2'):return lookup.get((fam,d,s,base,metric))
    def positive(r):return r is not None and r['ci_low'] is not None and r['ci_low']>0
    def sig(r):return positive(r) and r['significant_positive']
    verdict=[]
    def judge(j,raw,formal,detail):
        status='证据不足' if raw is None else '通过' if formal else '未通过'
        verdict.append(dict(criterion=j,status=status,original_numeric_threshold=raw,formal_pass=formal if raw is not None else None,detail=detail))
    r1=get('A1','B2_DUET_MaskAug','mse');r2=get('A1','B2_DUET_MaskAug','fault_mse')
    ready=r1 is not None and r2 is not None
    raw=bool(ready and positive(r1) and positive(r2) and r1['gain']>.03 and r2['gain']>.08)
    judge('J1',raw if ready else None,raw and sig(r1) and sig(r2),'四O2单元等权平均；MSE>3%，fault>8%，两项CI及Holm。')
    j2=[];j2formal=[]
    for base in ['B3_Impute_Linear_DUET','B3_Impute_CrossRidge_DUET','ChannelTokenFormer']:
        mse=get('A1',base,'mse');fault=get('A1',base,'fault_mse')
        j2.append(None if mse is None or fault is None else bool(mse['wins']>mse['cells']/2 and positive(fault)))
        j2formal.append(mse is not None and fault is not None and mse['wins']>mse['cells']/2 and sig(fault))
    judge('J2',None if None in j2 else all(j2),all(j2formal),'分别检验两类插补及已完成CTF；允许跳过项单列。')
    jr=[];jf=[]
    for base in ['A2_Dense_Exact','A3_LowRank_PlusConv']:
        a=get('A2',base,'mse');b=get('A2',base,'fault_mse')
        jr.append(None if a is None or b is None else positive(a) or positive(b));jf.append(sig(a) or sig(b))
    judge('J3a',None if None in jr else all(jr),all(jf),'对Dense与精确等容量LowRank分别要求总体或故障指标优势，并纳入多重校正。')
    a=get('A2','A4_Cluster_Hard','mse');b=get('A2','A4_Cluster_Hard','fault_mse')
    jb=None if a is None or b is None else bool((a['gain'] is not None and a['gain']>0) or (b['gain'] is not None and b['gain']>0))
    judge('J3b',jb,bool(jb),'STE硬划分；平均精度优势为裁定分支，跨界变量全部展示。')
    j4raw=[];j4formal=[]
    for d in ['AQBeijing66','AQBeijing_Heldout66']:
        a=selections.get(key(d,'O2','S4_Cluster_Full'));b=selections.get(key(d,'O2','A2_Dense_Exact'))
        err=get('A2','A2_Dense_Exact','mse',d);p=phys_lookup.get((d,'A5_Cluster_Random'))
        if a is None or b is None or err is None or p is None:j4raw.append(None);j4formal.append(False);continue
        saving=1-a['total_relation_parameters']/b['total_relation_parameters'];noninferior=err['gain'] is not None and err['gain']>=-.01
        j4raw.append(saving>=.35 and noninferior and positive(p));j4formal.append(saving>=.35 and noninferior and sig(p))
    judge('J4',None if None in j4raw else all(j4raw),all(j4formal),'两个66通道单元分别满足压缩、≤1%点估计非劣及站点配对margin优势；不宣称非劣置信区间检验。')
    j5=get('A1','S3_Base','healthy_mse');passed=None if j5 is None or j5['gain'] is None else j5['gain']>=-.01
    judge('J5',passed,bool(passed),'A1/A2去重为四O2单元，健康通道平均退化≤1%。')
    gains=[get('A3_'+t,'B1_DUET_ffill','mse',s='C1') for t in ['S3_ClipOnly','S3_AlignOnly']]
    expected=[key(d,'C1',m) for d,_ in a3 for m in ['B1_DUET_ffill','S3_ClipOnly','S3_AlignOnly','S3_Base']]
    j6=None
    if all(t in scores for t in expected) and all(g is not None and g['gain'] is not None for g in gains):
        subset=frame[frame.key.isin(expected)];means=subset.groupby('model').mse.mean()
        j6=bool(all(g['gain']>0 for g in gains) and means['S3_Base']<means.drop('S3_Base').min())
    judge('J6',j6,bool(j6),'两个组件各自平均相对MSE降幅>0，完整S3的等单元平均MSE严格最低。')
    rr=[get('A4',base,metric,'AQBeijing_Heldout66','RealBlock') for base in ['S3_Base','B2_DUET_MaskAug'] for metric in ['mse','fault_mse']]
    judge('J7',None if any(r is None for r in rr) else all(positive(r) for r in rr),all(sig(r) for r in rr),'真实遮挡下两个基线×两个指标全部满足有利CI及Holm。')
    write_json(OUT/'verdict.json',dict(criteria=verdict,completed=len(records),expected=58))
    runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8')) if (OUT/'runtime.json').exists() else {}
    gates=json.loads((HERE/'gate_results.json').read_text(encoding='utf-8')) if (HERE/'gate_results.json').exists() else {}
    runtime['analysis_seconds']=time.time()-analysis_start
    runtime['total_wall_seconds']=time.time()-json.loads((HERE/'session.json').read_text(encoding='utf-8'))['start_unix']
    write_json(OUT/'runtime.json',runtime)
    text=['# 阶段A：核心公平性与聚类归因裁定报告',
          f'已锁定单次测试 **{len(records)}/58**。正式执行耗时 {runtime.get("execution_seconds",0)/60:.2f} 分钟；含实现、门禁、冒烟的总墙钟 {runtime.get("total_wall_seconds",0)/60:.2f} 分钟。保护目录完整性：{runtime.get("protected","待核验")}。',
          '58个任务= A3 12 + A1 24 + A2新增18 + A4 4。A1/A2共有S4条目只引用一次。基础模型最多15轮，S4四轮重构及最多八轮联合训练；验证集早停属于预注册预算。',
          '## 预注册裁定',table(pd.DataFrame(verdict)),
          '统计的gain为1−目标误差/基线误差，正值有利。汇总按单元等权，2000次配对循环移动块Bootstrap，块长384原始行步；原始CI及双侧Bootstrap尾概率均保留。显著性正式结论另外要求子任务家族Holm校正。Bootstrap反映固定训练模型下的时间/站点采样不确定性，不覆盖训练种子变异。',
          '## A1：公平性与确认集',
          '所有预测指标均在训练统计归一化空间计分，排除原生NaN。故障与健康掩码在各模型间一致。确认集使用另六站的自身训练段训练，并非开发六站模型直接迁移到新站；其历史未用于调参基于任务声明和现有仓库记录，不能证明完整读取历史。']
    cols=['dataset','model','mse','mae','fault_mse','healthy_mse','train_seconds','test_seconds','peak_memory_mb','best_epoch','selected_stage']
    for label,condition in [('开发集',lambda d:d!='AQBeijing_Heldout66'),('确认集',lambda d:d=='AQBeijing_Heldout66')]:
        tags=[t for t,j in tasks.items() if 'A1' in j['task_groups'] and condition(j['dataset'])]
        text += ['### '+label,table(frame[frame.key.isin(tags)][cols] if len(frame) else frame)]
    text+=['## A2：七级归因消融',
           'LowRank对照采用未归一化双线性全簇Softmax，保留完全相同的E/P维度、门控、留一聚合、16维表征及K组多尺度卷积，关闭结构先验。其名称表示稠密低秩瓶颈，不表示另行引入的独立N×N图。Hard使用STE；Random的冻结参数仍计入存储参数。']
    tags=[t for t,j in tasks.items() if 'A2' in j['task_groups']]
    acols=cols+['total_relation_parameters','collaborator_parameters','temporal_parameters','total_model_parameters','trainable_model_parameters']
    text.append(table(frame[frame.key.isin(tags)][acols] if len(frame) else frame))
    ladder=[]
    for d,_ in a2:
        for target,base in [('A0_SlowBase_Only','S3_Base'),('A1_LinearLOO','A0_SlowBase_Only'),('A2_Dense_Exact','A1_LinearLOO'),('A3_LowRank_PlusConv','A2_Dense_Exact'),('S4_Cluster_Full','A3_LowRank_PlusConv')]:
            ta=key(d,'O2',target);ba=key(d,'O2',base)
            if ta not in scores or ba not in scores:continue
            row=dict(dataset=d,step=base+' → '+target)
            for metric in ['mse','fault_mse','healthy_mse']:
                num,den=METRICS[metric];a=scores[ta];b=scores[ba]
                row[metric+'_relative_gain']=1-(a[num].sum()/a[den].sum())/(b[num].sum()/b[den].sum()) if a[den].sum()>0 and b[den].sum()>0 and b[num].sum()>0 else None
            ladder.append(row)
    pd.DataFrame(ladder).to_csv(OUT/'attribution_steps.csv',index=False)
    text+=['### 逐步归因差值（描述性，不替代预注册比较）',table(pd.DataFrame(ladder))]
    text+=['### 物理耦合、RAIN门控与簇质量',table(pd.DataFrame(physical)),table(pd.DataFrame(rain)),table(pd.DataFrame(mass)),
           '站点Bootstrap按原始站点ID构建权重，排除所有同ID配对，包括有放回抽样产生的重复实例。只有一个唯一站点的样本拒绝并重抽；无效次数记录于统计表。跨站通道对没有被当成独立样本。',
           '### DEWP与CO的归属（不作事后筛选）',table(pd.DataFrame(overlaps)),
           '## A3：第3章双组件消融']
    tags=[t for t,j in tasks.items() if 'A3' in j['task_groups']]
    text.append(table(frame[frame.key.isin(tags)][cols] if len(frame) else frame))
    text+=['## A4：原生真实读数遮挡',
           '训练/验证无合成全局脉冲或丢包。测试半马尔可夫块只遮挡原生有限读数，目标20%，实际比例见数据审计。故障评分进一步要求未来96点全部原生有限；健康评分仍使用真实故障标志的补集。历史重构按被遮挡且原生有限的位置评分，使用各模型送入主干的恢复序列；重叠历史窗口会重复计数，所有模型口径一致。']
    tags=[t for t,j in tasks.items() if 'A4' in j['task_groups']]
    text.append(table(frame[frame.key.isin(tags)][cols+['reconstruction_mse','fault_count','reconstruction_count']] if len(frame) else frame))
    text+=['## 全部配对统计（含负收益和跨零区间）',table(comparisons),
           '## 论文题目与创新点建议']
    status={r['criterion']:r['status']=='通过' for r in verdict};core=all(status[j] for j in ['J1','J2','J4','J5','J6','J7'])
    if core and status['J3a'] and status['J3b']:
        text.append('本次证据支持同时讨论预测精度、关系压缩与物理结构价值，可保留《面向受损传感数据的抗损表征与软重叠双聚类预测研究》，并限定于已测试设置。')
    elif core and status['J3b'] and not status['J3a']:
        text.append('建议《面向受损传感数据的鲁棒双聚类时序预测研究》。将慢基线与跨通道恢复定位为精度主引擎；本次未证明软重叠聚类额外精度收益，其结构价值依据实际压缩率、硬划分比较和物理审计陈述。')
    else:
        text.append('当前未满足题目与第4章强创新主张的全部预注册条件。按裁定表保留失败及证据不足项，不预设定稿成功；J1未通过只能说明本次公平强基线比较未达门槛，不能单凭此结果断言增益全部来自遮挡增强。')
    if not status['J3a']:text.append('J3a未通过：本次实验未证明聚类相对稠密或等容量瓶颈的额外预测精度提升；不把统计未显著解释为严格等效。')
    text+=['## 工程审计与局限',
           'CTF使用官方类的隔离副本，逐样本缺失筛查向量化，修正预测头读取实际Global Token，保留官方归一化、注意力拓扑与Patch丢弃。全部改动有源码哈希与合成参考一致性门禁；这是修正版官方适配器。',
           f'因果及公式门禁通过：{gates.get("all_passed",False)}。参数压缩使用实际关系参数计算，绝不预填42.8%。全部模型训练前创建train令牌、测试前创建test令牌；重报表仅读充分统计量。',
           '原文数值门槛与Holm正式裁定分别展示；J3b主观物理解释不替代预注册数值分支。J4的1%非劣是预注册点估计阈值，不是经过功效设计的非劣检验。单种子结果不覆盖训练随机性。',
           '原始记录：`runs/config.json`、`runs/matrix.json`、`runs/registry/`、`runs/scores/`、`runs/epochs.jsonl`、`runs/audit/`、`runs/physical_margins.csv`、`runs/paired_bootstrap_holm.csv`。']
    if failures:text+=['### 失败及保护跳过记录','```json\n'+json.dumps(failures,ensure_ascii=False,indent=2)+'\n```']
    report=HERE/'阶段A_核心公平性与聚类归因裁定报告.md';report.write_text('\n\n'.join(text),encoding='utf-8')
    write_json(OUT/'report_audit.json',dict(completed=len(records),expected=58,inference_performed=False,report_sha256=digest(report),analysis_seconds_note='report generated after experiment runtime timestamp'))
    print('REPORT_READY',len(records),json.dumps(status),flush=True)
if __name__=='__main__':main()
