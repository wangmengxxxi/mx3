"""Model-free analysis of locked confirmation scores and fixed-epoch diagnostics."""
import json,time,math,hashlib
import numpy as np
import pandas as pd
from registry import HERE,OUT,key,matrix,primary_family,digest,write_json
REPS=10000
METRICS={'mse':('se','count'),'mae':('ae','count'),'fault_mse':('fault_se','fault_count'),'healthy_mse':('healthy_se','healthy_count'),'reconstruction_mse':('rec_se','rec_count')}
M0='M0_DUET_ffill';M1='M1_Ch3_Clip';M2='M2_Ch3_SlowBase';M4='M4_Cluster_Full';B2='B2_Fair_MaskAug';B3='B3_CrossRidge_DUET'
def stats(draws,point):
    finite=np.asarray(draws)[np.isfinite(draws)];good=len(finite)==REPS
    if not good:return dict(gain=float(point) if np.isfinite(point) else None,ci_low=None,ci_high=None,p=None,valid_replicates=len(finite))
    lo,hi=np.quantile(finite,[.025,.975]);p=min(1.,2*min((np.sum(finite<=0)+1)/(REPS+1),(np.sum(finite>=0)+1)/(REPS+1)))
    return dict(gain=float(point),ci_low=float(lo),ci_high=float(hi),p=float(p),valid_replicates=REPS)
def holm(rows,declared_count=None):
    valid=sorted([r for r in rows if r.get('p') is not None],key=lambda r:r['p']);count=declared_count or len(valid);running=0.
    for i,r in enumerate(valid):
        running=max(running,min(1.,r['p']*(count-i)));r['p_holm']=running
        r['significant_positive']=bool(running<.05 and r['ci_low']>0)
    for r in rows:r.setdefault('p_holm',None);r.setdefault('significant_positive',False)
def mdtable(df):
    if df.empty:return '暂无完整结果。\n'
    def fmt(x):
        if x is None or isinstance(x,(float,np.floating)) and not np.isfinite(x):return '—'
        if isinstance(x,(float,np.floating)):return f'{x:.6f}'
        return str(x).replace('|','／').replace('\n',' ')
    return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'
def export_table(name,df):
    df.to_csv(OUT/'tables'/f'{name}.csv',index=False)
    def escape(x):
        if x is None or isinstance(x,(float,np.floating)) and not np.isfinite(x):return '--'
        s=f'{x:.6f}' if isinstance(x,(float,np.floating)) else str(x)
        for a,b in [('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#')]:s=s.replace(a,b)
        return s.replace('±',r'$\pm$')
    tex='% UTF-8; include with booktabs and a Chinese-capable LaTeX setup.\n'
    tex+=r'\begin{tabular}{'+'l'*len(df.columns)+'}\n'+r'\toprule'+'\n'
    tex+=' & '.join(escape(c) for c in df.columns)+r' \\'+'\n'+r'\midrule'+'\n'
    for row in df.itertuples(index=False,name=None):tex+=' & '.join(escape(v) for v in row)+r' \\'+'\n'
    tex+=r'\bottomrule'+'\n'+r'\end{tabular}'+'\n';(OUT/'tables'/f'{name}.tex').write_text(tex,encoding='utf-8')

class Analysis:
    def __init__(self):
        self.scores={};self.selections={};self.records=[];self.diagnostics=[];self.index_cache={};self.draw_cache={};self.pair_cache={};self.exploratory=[]
        for tag,job in matrix().items():
            p=OUT/'registry'/f'{tag}.test.json'
            if not p.exists():continue
            te=json.loads(p.read_text(encoding='utf-8'))
            if te.get('status')!='complete':continue
            tr=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'));assert te['test_passes']==tr['train_count']==1
            sp=OUT/'scores'/f'{tag}.csv';assert digest(sp)==te['score_sha256'];assert te['checkpoint_sha256']==tr['checkpoint_sha256']
            self.scores[(tag,'main')]=pd.read_csv(sp);self.selections[tag]=tr;self.records.append({**tr,**te['metrics']})
            if te.get('diagnostic_result'):
                dp=OUT/'diagnostics'/f'{tag}.csv';assert digest(dp)==te['diagnostic_result']['score_sha256']
                self.scores[(tag,'epoch4')]=pd.read_csv(dp);self.diagnostics.append(te['diagnostic_result']['metrics'])
        self.frame=pd.DataFrame(self.records)
    def idx(self,d,s,origins):
        ident=(d,s)
        if ident not in self.index_cache:
            seed=int(hashlib.sha256(f'option1|2021|{d}|{s}'.encode()).hexdigest()[:8],16);rng=np.random.default_rng(seed)
            n=len(origins);stride=int(origins[1]-origins[0]);block=min(n,math.ceil(384/stride));chunks=math.ceil(n/block)
            starts=rng.integers(0,n,(REPS,chunks));idx=((starts[:,:,None]+np.arange(block))%n).reshape(REPS,-1)[:,:n].astype(np.int32)
            self.index_cache[ident]=(np.array(origins),idx)
            np.savez_compressed(OUT/'audit'/f'{d}__{s}.bootstrap_indices.npz',origins=origins,indices=idx)
        original,idx=self.index_cache[ident];np.testing.assert_array_equal(original,origins);return idx
    def draws(self,tag,variant,metric,d,s):
        ident=(tag,variant,metric)
        if ident not in self.draw_cache:
            df=self.scores[(tag,variant)];num,den=METRICS[metric];idx=self.idx(d,s,df.origin.to_numpy())
            # Bounded blocks keep the temporary arrays modest at 10,000 replicates.
            result=[];nv=df[num].to_numpy();dv=df[den].to_numpy()
            for part in np.array_split(idx,20):
                n=nv[part].sum(1);c=dv[part].sum(1);result.append(np.divide(n,c,out=np.full(len(part),np.nan),where=c>0))
            self.draw_cache[ident]=np.concatenate(result)
        return self.draw_cache[ident]
    def pair(self,cell,target,base,metric,variant='main',family='detail',record=True):
        d,s,seed=cell;ta=key(d,s,seed,target);ba=key(d,s,seed,base);cache=(tuple(cell),target,base,metric,variant)
        if (ta,variant) not in self.scores or (ba,variant) not in self.scores:return None
        if cache not in self.pair_cache:
            a=self.scores[(ta,variant)];b=self.scores[(ba,variant)];np.testing.assert_array_equal(a.origin,b.origin)
            av=self.draws(ta,variant,metric,d,s);bv=self.draws(ba,variant,metric,d,s)
            draws=np.divide(bv-av,bv,out=np.full(REPS,np.nan),where=bv>0)
            num,den=METRICS[metric];am=a[num].sum()/a[den].sum() if a[den].sum()>0 else np.nan;bm=b[num].sum()/b[den].sum() if b[den].sum()>0 else np.nan
            point=1-am/bm if bm>0 else np.nan
            row=dict(dataset=d,scenario=s,seed=seed,target=target,baseline=base,metric=metric,variant=variant,**stats(draws,point))
            self.pair_cache[cache]=(row,draws)
        row,draws=self.pair_cache[cache]
        if record:
            entry=dict(**row,family=family)
            identity=(family,cache)
            if not hasattr(self,'recorded'):self.recorded=set()
            if identity not in self.recorded:self.exploratory.append(entry);self.recorded.add(identity)
        return row,draws
    def aggregate(self,id,cells,target,base,metric,variant='main',family='detail'):
        pairs=[self.pair(c,target,base,metric,variant,family) for c in cells]
        ready=all(p is not None and p[0]['gain'] is not None for p in pairs)
        row=dict(id=id,target=target,baseline=base,metric=metric,variant=variant,cells=len(cells),available=sum(p is not None for p in pairs))
        if not ready:return dict(**row,gain=None,ci_low=None,ci_high=None,p=None,wins=None,valid_replicates=0)
        return dict(**row,wins=sum(p[0]['gain']>0 for p in pairs),**stats(np.stack([p[1] for p in pairs]).mean(0),np.mean([p[0]['gain'] for p in pairs])))

def structure(analysis):
    rows=[];rain=[];masses=[];memberships=[]
    for tag,tr in analysis.selections.items():
        if tr['model'] not in ['M4_Cluster_Full','M4_Cluster_Hard']:continue
        df=pd.read_csv(OUT/'memberships'/f'{tag}.csv',index_col=0);u=df.iloc[:,:-1].to_numpy();mass=u.sum(0);p=mass/mass.sum() if mass.sum()>0 else np.zeros_like(mass)
        entropy=float(-(p[p>0]*np.log(p[p>0])).sum()/np.log(len(p)))
        margin=None
        if len(df)==66:
            dot=u@u.T;same=[];different=[]
            for i,ni in enumerate(df.index):
                si,ci=ni.split('_',1)
                for j in range(i):
                    sj,cj=df.index[j].split('_',1)
                    if si==sj:continue
                    (same if ci==cj else different).append(dot[i,j])
            margin=float(np.mean(same)-np.mean(different))
        record=dict(key=tag,dataset=tr['dataset'],scenario=tr['scenario'],seed=tr['seed'],model=tr['model'],active_clusters=int((mass>1e-3).sum()),
            dead_clusters=int((mass<=1e-3).sum()),cluster_mass_entropy=entropy,coupling_margin=margin)
        rows.append(record)
        initial=json.loads((OUT/'audit'/f'{tag}.initial_gate.json').read_text(encoding='utf-8'))
        for i,name in enumerate(df.index):
            if name.endswith('_RAIN') or name=='RAIN':rain.append(dict(key=tag,channel=name,initial_gate=initial['gate'][i],final_gate=float(df.g_gate.iloc[i]),change=float(df.g_gate.iloc[i]-initial['gate'][i])))
            memberships.append(dict(key=tag,channel=name,g_gate=float(df.g_gate.iloc[i]),memberships=';'.join(f'{x:.8g}' for x in u[i])))
        for k,value in enumerate(mass):masses.append(dict(key=tag,cluster=k+1,effective_mass=float(value)))
    for name,data in [('structure',rows),('rain_gates',rain),('cluster_masses',masses),('memberships_all',memberships)]:pd.DataFrame(data).to_csv(OUT/f'{name}.csv',index=False)
    return pd.DataFrame(rows),pd.DataFrame(rain),pd.DataFrame(masses)

def main():
    tick=time.time();a=Analysis();frame=a.frame
    if frame.empty:
        (HERE/'方案一_全链路定稿确认报告.md').write_text('# 方案一确认实验\n\n尚无已完成测试，不能作效果结论。\n',encoding='utf-8');return
    frame.to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(a.diagnostics).to_csv(OUT/'diagnostic_metrics.csv',index=False)
    primary=[]
    for spec in primary_family():
        r=a.aggregate(spec['id'],spec['cells'],spec['target'],spec['baseline'],spec['metric'],family='primary_details')
        r['criterion']=spec['criterion'];primary.append(r)
    holm(primary,15);pd.DataFrame(primary).to_csv(OUT/'primary_tests.csv',index=False);pr={r['id']:r for r in primary}
    ds=['AQShunyi','Weather','AQBeijing_Heldout66'];c1=[(d,'C1',s) for d in ['ETTh1','AQShunyi','Weather'] for s in [2021,2022,2023]]
    six=[(d,s,2021) for s in ['O1','O2'] for d in ds];nine=[(d,'O2',s) for d in ds for s in [2021,2022,2023]]
    real=[('AQBeijing_Heldout66','RealBlock',2021)];o1=[(d,'O1',2021) for d in ds];short=[(d,'C1',2021) for d in ['ETTh1','AQShunyi','Weather']]
    structure_cells=[('Weather','O2',2021),('AQBeijing66','O2',2021),('AQBeijing_Heldout66','O2',2021)]+real
    extra={}
    def add(id,cells,t,b,m,variant='main',family='diagnostic'):
        r=a.aggregate(id,cells,t,b,m,variant,family);extra[id]=r;return r
    add('C1_M2_vs_M1',c1,M2,M1,'mse')
    for metric in ['mse','fault_mse']:add('B2_six_'+metric,six,M2,B2,metric)
    add('C1_M4_vs_M2',short,M4,M2,'mse')
    add('healthy_vs_M1',o1+nine+real,M4,M1,'healthy_mse')
    add('healthy_vs_M2',o1+nine+real,M4,M2,'healthy_mse')
    diag_cells=[(j['dataset'],j['scenario'],j['seed']) for j in matrix().values() if j['model']==M4]
    for scenario,cells in [('C1',short),('O1',o1),('O2',nine),('RealBlock',real),('ALL',diag_cells)]:
        for variant in ['main','epoch4']:
            for metric in ['mse','fault_mse','healthy_mse']:add(f'stage_{scenario}_{variant}_{metric}',cells,M4,M2,metric,variant,'stage_'+scenario)
    add('Hard_fault',structure_cells,M4,'M4_Cluster_Hard','fault_mse')
    for metric in ['fault_mse','reconstruction_mse']:
        add('Real_M2_M1_'+metric,real,M2,M1,metric);add('Real_M4_M2_'+metric,real,M4,M2,metric)
    for cell in o1+nine+real:
        for base in [M1,M2,B2,B3,'ChannelTokenFormer']:
            for metric in METRICS:
                if metric=='reconstruction_mse' and cell[1]!='RealBlock':continue
                a.pair(cell,M4,base,metric,family='scenario_'+cell[1])
    for cell in structure_cells:
        for base in ['M4_Dense_Exact','M4_Cluster_Hard']:
            for metric in ['mse','fault_mse','healthy_mse']:a.pair(cell,M4,base,metric,family='structure')
    for cell in six+real:
        for metric in ['mse','fault_mse','healthy_mse']:a.pair(cell,M2,B2,metric,family='fair_frontend')
    for family in {r['family'] for r in a.exploratory}:holm([r for r in a.exploratory if r['family']==family])
    detail=pd.DataFrame(a.exploratory);detail.to_csv(OUT/'exploratory_tests.csv',index=False);pd.DataFrame(extra.values()).to_csv(OUT/'diagnostic_aggregates.csv',index=False)
    st,rain,mass=structure(a)
    ratios=[]
    for d,s,seed in structure_cells:
        full=a.selections.get(key(d,s,seed,M4));dense=a.selections.get(key(d,s,seed,'M4_Dense_Exact'))
        if full is None or dense is None:continue
        pair=a.pair((d,s,seed),M4,'M4_Dense_Exact','mse',record=False)[0]
        ff=st[st.key==key(d,s,seed,M4)];hh=st[st.key==key(d,s,seed,'M4_Cluster_Hard')]
        ratios.append(dict(dataset=d,scenario=s,seed=seed,channels=66 if d.startswith('AQBeijing') else 21,
            relation_saving=1-full['total_relation_parameters']/dense['total_relation_parameters'],mse_degradation=-pair['gain'],
            full_active=int(ff.active_clusters.iloc[0]) if len(ff) else None,hard_active=int(hh.active_clusters.iloc[0]) if len(hh) else None))
    pd.DataFrame(ratios).to_csv(OUT/'structure_comparison.csv',index=False)
    verdict=[]
    def judge(k,condition,reason):verdict.append(dict(criterion=k,status='证据不足' if condition is None else '通过' if condition else '未达到预设目标',passed=condition,explanation=reason))
    def ready(rows):return all(r is not None and r.get('gain') is not None for r in rows)
    def sig(r):return bool(r.get('significant_positive',False))
    rr=[pr['K1_'+M1],pr['K1_'+M2],extra['C1_M2_vs_M1']]
    judge('K1',bool(all(sig(r) and r['gain']>.03 for r in rr[:2]) and rr[2]['gain']>=-.005) if ready(rr) else None,'C1九单元：两个模型对M0均>3%且主族显著；M2对M1平均退化≤0.5%。')
    rr=[pr['K2_six'],pr['K2_nine'],extra['B2_six_mse'],extra['B2_six_fault_mse']]
    judge('K2',bool(all(sig(r) and r['gain']>.12 for r in rr[:2]) and any(r['gain']>=-.01 for r in rr[2:])) if ready(rr) else None,'两个汇总范围慢基线故障收益>12%且主族显著；对B2总体或故障平均退化≤1%视为实用持平，不称统计等效。')
    rr=[r for r in primary if r['criterion']=='K3'];judge('K3',bool(all(sig(r) and r['gain']>.05 for r in rr)) if ready(rr) else None,'O1、O2九种子单元、RealBlock三项故障净增益均>5%且主族显著。')
    rr=[r for r in primary if r['criterion']=='K4'];judge('K4',bool(all(sig(r) for r in rr) and all(r['wins']>r['cells']/2 for r in rr if r['metric']=='mse')) if ready(rr) else None,'Ridge六单元及九种子单元、CTF六单元；总体多数单元胜出，总体及故障主族显著。')
    valid_ratios=len(ratios)==4 and all(r['full_active'] is not None and r['hard_active'] is not None for r in ratios)
    k5=None
    if valid_ratios and ready([extra['Hard_fault']]):
        k5=bool(all(r['relation_saving']>=.35 and r['mse_degradation']<=.01 for r in ratios if r['channels']==66)
            and np.mean([r['full_active']-r['hard_active'] for r in ratios])>0 and extra['Hard_fault']['gain']>=0)
    judge('K5',k5,'三个66通道单元满足关系节省≥35%及MSE退化≤1%；四结构单元平均活跃簇更多、故障平均不劣于Hard。逐单元边界另列。')
    rr=[extra['C1_M4_vs_M2'],extra['healthy_vs_M1']];judge('K6',bool(all(r['gain']>=-.01 for r in rr)) if ready(rr) else None,'原文主判据：C1总体对M2，其他13单元健康对M1。M4对M2健康退化另列，不能被此判据掩盖。')
    rr=[extra['Real_M2_M1_'+m] for m in ['fault_mse','reconstruction_mse']]+[extra['Real_M4_M2_'+m] for m in ['fault_mse','reconstruction_mse']]+[pr['K7_'+m] for m in ['fault_mse','reconstruction_mse']]
    judge('K7',bool(all(r['gain']>0 for r in rr[:4]) and all(sig(r) for r in rr[4:])) if ready(rr) else None,'RealBlock故障预测及历史重构均M4<M2<M1，M4对Ridge两个终点主族显著。')
    write_json(OUT/'verdict.json',dict(completed=len(frame),expected=106,primary_hypotheses=15,criteria=verdict))
    # Dataset/scenario seed summaries show actual n; singleton CTF has no invented std.
    numeric=['mse','mae','fault_mse','healthy_mse','reconstruction_mse']
    summary=frame.groupby(['dataset','scenario','model'])[numeric].agg(['mean','std','count'])
    summary.columns=['_'.join(c) for c in summary.columns];summary=summary.reset_index();summary.to_csv(OUT/'seed_summary.csv',index=False)
    display=summary[['dataset','scenario','model']].copy();display['数据分组']=np.where(display.dataset=='AQBeijing_Heldout66','既定六站确认数据','开发数据')
    for m in numeric:
        display[m+' Mean ± Std']=[f'{x:.6f} ± {y:.6f} (n={int(n)})' if n>1 else f'{x:.6f} (n={int(n)})' if n else '—' for x,y,n in zip(summary[m+'_mean'],summary[m+'_std'],summary[m+'_count'])]
    t1=display[display.scenario=='C1'];t2=display[display.scenario.isin(['O1','O2'])]
    cols=['dataset','scenario','seed','model','mse','mae','fault_mse','healthy_mse','collaborator_parameters','total_relation_parameters','total_model_parameters','train_seconds','inference_ms_per_origin','peak_memory_mb','best_epoch','selected_stage']
    t3=frame[(frame.seed==2021)&frame.model.isin([M1,B2,M2,'M4_Dense_Exact','M4_Cluster_Hard',M4])][cols].copy()
    if len(st):t3=t3.merge(st.drop(columns=['key']),on=['dataset','scenario','seed','model'],how='left')
    t4=frame[frame.scenario=='RealBlock'][cols+['reconstruction_mse','fault_count','reconstruction_count']]
    for name,table in [('表1_C1三种子',t1),('表2_O1_O2对比与三种子',t2),('表3_递进与结构审计',t3),('表4_RealBlock',t4)]:export_table(name,table)
    weather=detail[(detail.dataset=='Weather')&(detail.target==M4)&(detail.baseline==B3)&(detail.family=='scenario_O1') | (detail.dataset=='Weather')&(detail.target==M4)&(detail.baseline==B3)&(detail.family=='scenario_O2')]
    weather.to_csv(OUT/'weather_ridge_boundary.csv',index=False)
    stage_rows=[]
    for cell in diag_cells:
        d,s,seed=cell;ma=a.selections.get(key(d,s,seed,M4));mb=a.selections.get(key(d,s,seed,M2))
        if ma is None or mb is None:continue
        row=dict(dataset=d,scenario=s,seed=seed,M2_selected_stage=mb['selected_stage'],M2_best_epoch=mb['best_epoch'],M4_selected_stage=ma['selected_stage'],M4_best_epoch=ma['best_epoch'])
        for metric in ['mse','fault_mse','healthy_mse']:
            for variant in ['main','epoch4']:
                pair=a.pair(cell,M4,M2,metric,variant,record=False)
                row[variant+'_'+metric+'_gain']=pair[0]['gain'] if pair else None
        stage_rows.append(row)
    stage_df=pd.DataFrame(stage_rows);stage_df.to_csv(OUT/'stage1_diagnostic.csv',index=False)
    # All five answers are numerical and distinguish usefulness from preset pass status.
    def effect(r):
        if r is None or r.get('gain') is None:return '证据尚不完整'
        ci=f'，95%CI [{100*r["ci_low"]:.2f}%, {100*r["ci_high"]:.2f}%]' if r.get('ci_low') is not None else '，CI不可评估'
        return f'相对降幅 {100*r["gain"]:.2f}%'+ci
    stable=[]
    for d in ds:
        for target,base in [(M2,M1),(M4,M2),(M4,B3)]:
            for metric in ['mse','fault_mse','healthy_mse']:
                pairs=[a.pair((d,'O2',seed),target,base,metric,record=False) for seed in [2021,2022,2023]]
                if all(p is not None and p[0]['gain'] is not None for p in pairs):
                    vals=[p[0]['gain'] for p in pairs];stable.append(dict(dataset=d,target=target,baseline=base,metric=metric,seed2021=vals[0],seed2022=vals[1],seed2023=vals[2],wins=sum(v>0 for v in vals),mean_gain=float(np.mean(vals)),std_gain=float(np.std(vals,ddof=1))))
    stable_df=pd.DataFrame(stable);stable_df.to_csv(OUT/'seed_gain_consistency.csv',index=False)
    q1='C1：M1对M0'+effect(pr['K1_'+M1])+'；M2对M0'+effect(pr['K1_'+M2])+'；M2对M1'+effect(extra['C1_M2_vs_M1'])+'。O1/O2慢基线故障收益：'+effect(pr['K2_six'])+'。'
    q2='M2对修复B2，O1+O2六单元总体'+effect(extra['B2_six_mse'])+'；故障'+effect(extra['B2_six_fault_mse'])+'。M2前端N参数，B2前端545N参数；M2额外使用192有效观测历史，不能称严格等容量或信息完全等价。'
    q3='长断连及真实遮挡汇总M4对M2健康指标：'+effect(extra['healthy_vs_M2'])+'。全部17配对单元选定检查点健康指标：'+effect(extra['stage_ALL_main_healthy_mse'])+'；固定第4轮：'+effect(extra['stage_ALL_epoch4_healthy_mse'])+'。'
    if len(stable_df):
        sample=stable_df[(stable_df.target==M4)&(stable_df.baseline==M2)&(stable_df.metric=='fault_mse')]
        q4='O2中M4相对M2故障指标逐数据集胜出种子数：'+'；'.join(f'{r.dataset} {int(r.wins)}/3' for r in sample.itertuples())+'。Mean±Std与全部逐种子结果同时交付；时间块CI不等于训练种子总体置信区间。'
    else:q4='三种子任务未齐，不作稳定性结论。'
    wp=[a.pair(('Weather','O2',s),M4,B3,'mse',record=False) for s in [2021,2022,2023]]
    q5='Weather O2三个种子总体MSE：'+'；'.join(f'{2021+i} '+effect(p[0] if p else None) for i,p in enumerate(wp))+'。O1及故障/健康对照见专表；强瞬时耦合仅作为可能解释，不作已验证机制结论。'
    answers=pd.DataFrame([
        [1,'新第3章组合及C1影响',q1,'按C1与断连收益分别确定适用范围；不从旧S3结果推断新架构。'],
        [2,'慢基线与修复卷积基线',q2,'效果接近且参数更少可支持简约性；不要求严格等容量，也不预设慢基线获胜。'],
        [3,'健康退化及阶段混杂',q3,'若仍退化，明确代价与故障收益；固定Stage1仅减少阶段混杂，不证明零负迁移。'],
        [4,'三种子稳健性',q4,'少数种子失利是波动证据，不直接否定方案；持续反向的核心收益才需针对性修订。'],
        [5,'Weather对Ridge的边界',q5,'打平、优势有限或落后均可形成适用边界，不作全场景优越主张。']],columns=['问题编号','问题','本轮实测回答','中期与论文影响'])
    answers.to_csv(OUT/'五个问题答复.csv',index=False)
    runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8')) if (OUT/'runtime.json').exists() else {}
    runtime['analysis_seconds']=time.time()-tick;runtime['total_wall_seconds']=time.time()-json.loads((HERE/'session.json').read_text(encoding='utf-8'))['start_unix'];write_json(OUT/'runtime.json',runtime)
    selected_stages=frame.groupby(['model','selected_stage']).size().reset_index(name='count')
    text=['# 方案一全链路定稿确认报告（中期前验证）',
        f'完成 **{len(frame)}/106** 个唯一训练及测试任务；固定第4轮诊断 **{len(a.diagnostics)}/34** 条。正式执行 {runtime.get("execution_seconds",0)/60:.2f} 分钟，含准备与统计总墙钟 {runtime["total_wall_seconds"]/60:.2f} 分钟。历史目录完整性：{runtime.get("protected","待核验")}。',
        '本轮目标是回答第3章组合、公平卷积对照、健康通道代价、种子稳定性及Weather边界。K1—K7保留预设数值门槛，但不是硕士论文能否继续的全或无门槛。不要求所有单元获胜；模型设计缺陷、证据不足和可接受边界分别说明。',
        '## 一、五个问题的直接回答',mdtable(answers),
        '## 二、K1—K7与15项主检验',mdtable(pd.DataFrame(verdict)),mdtable(pd.DataFrame(primary)),
        '相对降幅=1−目标误差/基线误差，正值有利。10,000次配对循环移动块Bootstrap，384原始行步；同数据集场景跨模型和跨种子共享时间块，聚合按声明单元等权。双侧尾概率加一修正最小p=2/10001≈0.000200；15项主族最小Holm p≈0.003000，可以低于0.05。主族与探索性明细分开。区间反映既定数据集与已训练种子条件下时间采样不确定性，不能替代种子总体推断。',
        '## 三、四张核心表',
        '### 表1：C1三种子',mdtable(t1),
        '### 表2：O1/O2主对比及三种子',mdtable(t2),
        '### 表3：递进与结构审计',mdtable(t3),
        '### 表4：RealBlock预测与重构',mdtable(t4),
        '各表CSV和UTF-8 LaTeX三线表片段位于runs/tables；多列长表可按论文版式拆分。只有实际三个种子的模型报告三种子Std，单种子模型明确标n=1。',
        '## 四、健康通道及固定Stage1诊断',mdtable(stage_df),mdtable(pd.DataFrame([r for id,r in extra.items() if id.startswith('stage_') or id.startswith('healthy_')])),
        '诊断检查点固定为第4轮结束，M2和M4在该阶段共享本轮M1主干且主干哈希未变。诊断与正式选定检查点在预登记测试会话中执行，相同状态直接复用预测；不参与选优。不同前端结构和损失仍可能影响比较，固定阶段不等于消除所有因素。输入有效观测恒等保真也不保证整个预测网络的健康通道输出不变。',
        '## 五、结构、RAIN与种子审计',mdtable(pd.DataFrame(ratios)),mdtable(st),mdtable(rain),mdtable(mass),mdtable(stable_df),mdtable(selected_stages),
        'RAIN门控初始化由训练相关性rmax给出，表中同时列初值、终值和变化。不能把高低门控完全归因于聚类迭代独立涌现。活跃簇阈值为质量>1e-3；熵为簇质量归一化熵。关系参数与前端总参数、整个模型参数分别列示，不混用压缩比例。',
        '## 六、Weather与跨通道岭回归边界',mdtable(weather),
        'Weather强瞬时相关结构可能有利于同一时刻同伴岭回归，但本次未进行机制干预实验，不能将该解释当成实验证实的原因。局部持平或落后不等于所有多站传感场景无效。',
        '## 七、中期推进与论文口径',
        '第3章应依据新账本表述裁剪和慢统计各自适用场景；若慢基线在C1退化，明确其主要针对长断连，不写全场景增益。与B2的比较支持具体前端设置下的效果/参数权衡，不能推导统计模型普遍优于黑盒模型。第4章区分故障恢复收益、健康代价与结构压缩；聚类精度持平时仍可讨论结构价值，但不能声称其独立精度优越。',
        '已完成本轮实现、公平性和数据协议检查，可用实测表开展中期汇报及章节写作。是否需要再改架构，应围绕核心故障恢复是否稳定有效判断，不因一项预设阈值未过就推翻整套方案。以下结果建议用于具体修订：',
        '\n'.join('- '+r['criterion']+'：'+r['status']+'；'+r['explanation'] for r in verdict),
        '## 八、完整明细与审计边界',mdtable(detail),
        '后六站在阶段A已使用过，本轮是冻结方案后的重复验证，不是从未见过的确认测试。开发集与既定六站确认数据均只用各自训练段归一化、初始化和拟合；纯M1热启动替代所有旧S3权重。教师分支和对齐损失完全移除。单通道仅指新增前端，DUET主干仍包含其原有通道建模。',
        '故障标志为起点前一步处于合成离线块且实际maskgap≥24；C1没有块状故障，fault_mse为缺省而非0。RealBlock额外要求未来96步全原生有限；未满足完整性要求的故障通道不改归健康。历史恢复对原生有限且被人工遮挡的位置计分，重叠窗口重复计数，各模型口径一致。',
        '所有训练采用相同批次顺序，增强按单元/epoch/batch固定；基础最多15轮，两阶段4+最多8轮，验证早停属于预算。额外阶段诊断不新增训练任务，未根据测试选择检查点。完整失败和中断记录应保留，未完成条目不能作肯定结论。',
        '证据文件：runs/config.json、runs/matrix.json、runs/primary_tests.csv、runs/exploratory_tests.csv、runs/registry、runs/scores、runs/diagnostics、runs/audit、gate_results.json。']
    report=HERE/'方案一_全链路定稿确认报告.md';report.write_text('\n\n'.join(text),encoding='utf-8')
    write_json(OUT/'report_audit.json',dict(completed=len(frame),diagnostic_records=len(a.diagnostics),expected=106,primary_tests=15,bootstrap_replicates=REPS,inference_performed=False,report_sha256=digest(report)))
    print('REPORT_READY',len(frame),[(r['criterion'],r['status']) for r in verdict],flush=True)
if __name__=='__main__':main()
