"""Read locked scores only; no training, inference, or historical writes."""
import json,time
import numpy as np
import pandas as pd
from registry import HERE,OUT,BASE,CANDIDATE,matrix,key,digest,write_json,primary_family
from analysis import Analysis,holm,mdtable,export_table,M0,M1,M2,M4,B2,B3

DS=['AQShunyi','Weather','AQBeijing_Heldout66']
O1=[(d,'O1',2021) for d in DS]
O2=[(d,'O2',s) for d in DS for s in [2021,2022,2023]]
REAL=[('AQBeijing_Heldout66','RealBlock',2021)]
STRUCT=[('Weather','O2',2021),('AQBeijing66','O2',2021),('AQBeijing_Heldout66','O2',2021)]+REAL
C1=[(d,'C1',2021) for d in ['ETTh1','AQShunyi','Weather']]
SIX=[(d,s,2021) for s in ['O1','O2'] for d in DS]
ALL=[(j['dataset'],j['scenario'],j['seed']) for j in matrix().values()]
FAULT=[c for c in ALL if c[1]!='C1']

def structure(a):
    rows=[];rain=[];massrows=[];members=[];initial=[]
    for tag,tr in a.selections.items():
        if tr['model'] not in [M4,CANDIDATE,'M4_Cluster_Hard']:continue
        directory=OUT if tr['model']==CANDIDATE else BASE/'runs'
        df=pd.read_csv(directory/'memberships'/f'{tag}.csv',index_col=0);u=df.iloc[:,:-1].to_numpy();mass=u.sum(0)
        p=mass/mass.sum();entropy=float(-(p[p>0]*np.log(p[p>0])).sum()/np.log(len(p)));margin=None
        if len(df)==66:
            dot=u@u.T;same=[];different=[]
            for i,ni in enumerate(df.index):
                si,ci=ni.split('_',1)
                for j in range(i):
                    sj,cj=df.index[j].split('_',1)
                    if si!=sj:(same if ci==cj else different).append(dot[i,j])
            margin=float(np.mean(same)-np.mean(different))
        rows.append(dict(key=tag,dataset=tr['dataset'],scenario=tr['scenario'],seed=tr['seed'],model=tr['model'],
            active_clusters=int((mass>1e-3).sum()),dead_clusters=int((mass<=1e-3).sum()),cluster_mass_entropy=entropy,coupling_margin=margin))
        gates=json.loads((directory/'audit'/f'{tag}.initial_gate.json').read_text(encoding='utf-8'))['gate']
        for i,name in enumerate(df.index):
            members.append(dict(key=tag,channel=name,gate=float(df.g_gate.iloc[i]),memberships=';'.join(map(str,u[i]))))
            if name.endswith('_RAIN') or name=='RAIN':rain.append(dict(key=tag,channel=name,initial_gate=gates[i],final_gate=float(df.g_gate.iloc[i])))
        for k,v in enumerate(mass):massrows.append(dict(key=tag,cluster=k,effective_mass=float(v)))
        if tr['model']==CANDIDATE:
            ini=json.loads((OUT/'initialization'/f'{tag}.json').read_text(encoding='utf-8'))
            initial.append(dict(key=tag,group_sizes=str(ini['group_sizes']),assignment_agreement=ini['assignment_agreement'],
                initial_active_clusters=int((np.array(ini['initial_memberships']).sum(0)>1e-3).sum()),final_active_clusters=rows[-1]['active_clusters']))
    for name,records in [('structure',rows),('rain_gates',rain),('cluster_masses',massrows),('memberships_all',members),('initialization_summary',initial)]:
        pd.DataFrame(records).to_csv(OUT/f'{name}.csv',index=False)
    return pd.DataFrame(rows),pd.DataFrame(rain),pd.DataFrame(massrows),pd.DataFrame(initial)

def candidate_criteria(a,st,target):
    primary=[]
    for spec in primary_family():
        r=a.aggregate(spec['id'],spec['cells'],target if spec['target']==M4 else spec['target'],spec['baseline'],spec['metric'],family='candidate_primary_details')
        r['criterion']=spec['criterion'];primary.append(r)
    holm(primary,15);pr={r['id']:r for r in primary};verdict=[]
    def ag(cells,t,b,metric):return a.aggregate('criterion_component',cells,t,b,metric,family='criterion_components')
    def judge(k,c,note):verdict.append(dict(criterion=k,status='通过' if c else '未达到预设目标',passed=bool(c),explanation=note))
    def sig(r):return r['significant_positive']
    c1nine=[(d,'C1',s) for d in ['ETTh1','AQShunyi','Weather'] for s in [2021,2022,2023]]
    judge('K1',all(sig(pr['K1_'+m]) and pr['K1_'+m]['gain']>.03 for m in [M1,M2]) and ag(c1nine,M2,M1,'mse')['gain']>=-.005,'M1/M2未改变，原口径复用。')
    judge('K2',all(sig(pr['K2_'+s]) and pr['K2_'+s]['gain']>.12 for s in ['six','nine']) and any(ag(SIX,M2,B2,m)['gain']>=-.01 for m in ['mse','fault_mse']),'M2与公平B2未改变，原口径复用。')
    judge('K3',all(sig(r) and r['gain']>.05 for r in primary if r['criterion']=='K3'),'O1/O2/RealBlock故障净收益均>5%且15项候选族Holm显著。')
    kr=[r for r in primary if r['criterion']=='K4']
    judge('K4',all(sig(r) for r in kr) and all(r['wins']>r['cells']/2 for r in kr if r['metric']=='mse'),'Ridge及CTF按原范围汇总，主族Holm与多数胜出条件均满足。')
    ratios=[]
    for cell in STRUCT:
        full=a.selections[key(*cell,target)];dense=a.selections[key(*cell,'M4_Dense_Exact')]
        ff=st[st.key==key(*cell,target)].iloc[0];hh=st[st.key==key(*cell,'M4_Cluster_Hard')].iloc[0]
        ratios.append(dict(dataset=cell[0],scenario=cell[1],seed=cell[2],model=target,
            relation_saving=1-full['total_relation_parameters']/dense['total_relation_parameters'],
            mse_degradation=-a.pair(cell,target,'M4_Dense_Exact','mse',record=False)[0]['gain'],
            full_active=int(ff.active_clusters),hard_active=int(hh.active_clusters),
            collaborator_parameters=full['collaborator_parameters'],dense_collaborator_parameters=dense['collaborator_parameters']))
    judge('K5',all(r['relation_saving']>=.35 and r['mse_degradation']<=.01 for r in ratios if r['dataset'].startswith('AQBeijing'))
        and np.mean([r['full_active']-r['hard_active'] for r in ratios])>0 and ag(STRUCT,target,'M4_Cluster_Hard','fault_mse')['gain']>=0,
        '三个66通道关系节省≥35%、MSE退化≤1%；四结构单元平均活跃簇更多且故障不劣。')
    judge('K6',ag(C1,target,M2,'mse')['gain']>=-.01 and ag(O1+O2+REAL,target,M1,'healthy_mse')['gain']>=-.01,
        '沿用原C1对M2、其余13单元健康对M1口径；另报告全部17单元健康对M2。')
    judge('K7',all(ag(REAL,t,b,m)['gain']>0 for t,b in [(M2,M1),(target,M2)] for m in ['fault_mse','reconstruction_mse'])
        and all(sig(pr['K7_'+m]) for m in ['fault_mse','reconstruction_mse']),
        '真实遮挡故障预测及重构递进改善，对Ridge两指标均候选族Holm显著。')
    return primary,verdict,ratios

def effect(r):
    if r.get('gain') is None:return '不可评估'
    ci=f"，95%CI [{100*r['ci_low']:.2f}%, {100*r['ci_high']:.2f}%]" if r.get('ci_low') is not None else '，区间不可评估'
    return f"{100*r['gain']:.2f}%"+ci

def recommendation(mse,fault,healthy,benefits):
    if any(r['gain']<-.01 for r in [mse,fault,healthy]) or any(r['gain']<=0 for r in benefits):return '不建议替换'
    if max(mse['gain'],fault['gain'])>=.01:return '值得考虑采用'
    return '差异有限或存在权衡'

def main():
    tick=time.time();a=Analysis();assert len(a.records)==123
    a.frame.to_csv(OUT/'all_reused_and_new_metrics.csv',index=False)
    a.frame[a.frame.model==CANDIDATE].to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame([r for r in a.diagnostics if r['model']==CANDIDATE]).to_csv(OUT/'diagnostic_metrics.csv',index=False)
    primary=[a.aggregate('new_vs_old_mse',ALL,CANDIDATE,M4,'mse',family='new_old_primary'),
             a.aggregate('new_vs_old_fault',FAULT,CANDIDATE,M4,'fault_mse',family='new_old_primary')]
    holm(primary,2);pd.DataFrame(primary).to_csv(OUT/'primary_comparison.csv',index=False)
    health=a.aggregate('new_vs_old_healthy',ALL,CANDIDATE,M4,'healthy_mse',family='health')
    benefits=[a.aggregate(name,c,CANDIDATE,M2,'fault_mse',family='benefit') for name,c in [('O1',O1),('O2',O2),('RealBlock',REAL)]]
    decision=recommendation(primary[0],primary[1],health,benefits)
    aggregate=[];paired=[];stage=[]
    def both(id,cells,base,metric,variant='main'):
        old=a.aggregate(id+'_old',cells,M4,base,metric,variant,family=id)
        new=a.aggregate(id+'_new',cells,CANDIDATE,base,metric,variant,family=id)
        aggregate.extend([old,new]);return dict(comparison=id,baseline=base,metric=metric,variant=variant,cells=len(cells),
            old_gain=old['gain'],new_gain=new['gain'],gain_change_pp=100*(new['gain']-old['gain']) if old['gain'] is not None and new['gain'] is not None else None,
            old_effect=effect(old),new_effect=effect(new))
    sixrows=[]
    for name,cells in [('O1',O1),('O2',O2),('RealBlock',REAL),('前六站O2',[('AQBeijing66','O2',2021)])]:
        sixrows.append(dict(question='1 故障净收益',**both(name+'_fault_M2',cells,M2,'fault_mse')))
    for variant in ['main','epoch4']:
        sixrows.append(dict(question='2 健康代价',**both('healthy_ALL_'+variant,ALL,M2,'healthy_mse',variant)))
        sixrows.append(dict(question='2 Weather健康',**both('healthy_weather_'+variant,[('Weather','O2',s) for s in [2021,2022,2023]],M2,'healthy_mse',variant)))
    for cell in STRUCT:
        for metric in ['mse','fault_mse','healthy_mse']:
            sixrows.append(dict(question='3 稠密图差距',**both('__'.join(map(str,cell))+'_Dense_'+metric,[cell],'M4_Dense_Exact',metric)))
    sixrows.append(dict(question='4 硬聚类对照',**both('structure_Hard_fault',STRUCT,'M4_Cluster_Hard','fault_mse')))
    for s in [2021,2022,2023]:
        for metric in ['mse','fault_mse','healthy_mse']:
            sixrows.append(dict(question='5 Weather对Ridge',**both(f'Weather_O2_{s}_{metric}',[('Weather','O2',s)],B3,metric)))
    for metric in ['mse','fault_mse','healthy_mse']:
        sixrows.append(dict(question='5 Weather三种子汇总',**both('Weather_O2_all_'+metric,[('Weather','O2',s) for s in [2021,2022,2023]],B3,metric)))
    for metric in ['fault_mse','reconstruction_mse']:
        sixrows.append(dict(question='6 RealBlock对Ridge',**both('RealBlock_Ridge_'+metric,REAL,B3,metric)))
    for cell in ALL:
        old=a.selections[key(*cell,M4)];new=a.selections[key(*cell,CANDIDATE)];m2=a.selections[key(*cell,M2)]
        row=dict(dataset=cell[0],scenario=cell[1],seed=cell[2],old_selected_stage=old['selected_stage'],old_best_epoch=old['best_epoch'],
            new_selected_stage=new['selected_stage'],new_best_epoch=new['best_epoch'],M2_selected_stage=m2['selected_stage'],M2_best_epoch=m2['best_epoch'])
        for variant in ['main','epoch4']:
            for metric in ['mse','fault_mse','healthy_mse']:
                pair=a.pair(cell,CANDIDATE,M4,metric,variant,family='paired_'+variant)
                paired.append(pair[0]);row[variant+'_'+metric+'_gain']=pair[0]['gain']
                if metric=='healthy_mse':
                    for model,label in [(M4,'old'),(CANDIDATE,'new')]:row[variant+'_'+label+'_healthy_vs_M2']=a.pair(cell,model,M2,metric,variant,family='health_M2')[0]['gain']
        stage.append(row)
    st,rain,masses,initial=structure(a)
    cp,verdict,ratios=candidate_criteria(a,st,CANDIDATE)
    # Independent reproduction of original criteria/numbers from immutable origin scores.
    op,ov,orr=candidate_criteria(a,st,M4)
    original=pd.read_csv(BASE/'runs/primary_tests.csv').set_index('id')
    for r in op:
        for col in ['gain','ci_low','ci_high','p','p_holm']:assert np.isclose(r[col],original.loc[r['id'],col],rtol=1e-10,atol=1e-12),(r['id'],col)
    assert [r['passed'] for r in ov]==[r['passed'] for r in json.loads((BASE/'runs/verdict.json').read_text(encoding='utf-8'))['criteria']]
    pd.DataFrame(cp).to_csv(OUT/'candidate_primary15.csv',index=False)
    pd.DataFrame(ratios+orr).to_csv(OUT/'structure_comparison.csv',index=False)
    vd=pd.DataFrame(verdict);vd['original_status']=[r['status'] for r in ov]
    pd.DataFrame(aggregate+[health]).to_csv(OUT/'aggregates.csv',index=False)
    for family in {r['family'] for r in a.exploratory}:holm([r for r in a.exploratory if r['family']==family])
    pd.DataFrame(a.exploratory).to_csv(OUT/'exploratory_tests.csv',index=False)
    shared=a.frame[a.frame.model.isin([M4,CANDIDATE])]
    metrics=['mse','mae','fault_mse','healthy_mse','reconstruction_mse']
    seed=shared.groupby(['dataset','scenario','model'])[metrics].agg(['mean','std','count']);seed.columns=['_'.join(c) for c in seed.columns];seed=seed.reset_index()
    gains=pd.DataFrame(paired);gains.to_csv(OUT/'paired_gains.csv',index=False);seed.to_csv(OUT/'seed_summary.csv',index=False)
    for name,df in [('表1_新旧17单元',shared[['dataset','scenario','seed','model']+metrics+['best_epoch','selected_stage','train_seconds','peak_memory_mb','collaborator_parameters','total_relation_parameters','total_model_parameters']]),
        ('表2_六项问题对照',pd.DataFrame(sixrows)),('表3_固定阶段诊断',pd.DataFrame(stage)),('表4_结构与簇审计',st),('表5_K判据探索',vd),('表6_三种子统计',seed)]:export_table(name,df)
    write_json(OUT/'verdict.json',dict(recommendation=decision,automatic_switch=False,default_model=M4,complete=17,primary2=primary,healthy=health,
        retained_M2_fault=benefits,candidate_criteria=verdict,original_criteria=ov))
    runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'));runtime['analysis_seconds']=time.time()-tick;write_json(OUT/'runtime.json',runtime)
    rows=pd.DataFrame(sixrows)
    text=['# 第四章谱聚类初始化探索报告',
        f'完成17/17个新增训练与单次测试，17个固定第4轮诊断。原106项账本仅只读复用。预先固定规则建议：**{decision}**；默认仍为原方案，等待用户决定，不改论文定稿文档。',
        '## 一、主要结论',f'候选相对原方案：17单元总体MSE平均降幅 {effect(primary[0])}；14单元故障MSE平均降幅 {effect(primary[1])}；17单元健康MSE平均降幅 {effect(health)}。',
        mdtable(pd.DataFrame(primary)),
        '正降幅表示候选更好，负值表示退化；变化列为收益变化的百分点。两项新旧主比较使用独立的2项Holm族。六项问题的区间均为未校正95%区间，其探索性逐单元Holm见明细；候选K判据另用原15项族，不与新旧两项族混合。',
        '## 二、六项收益和不足的配对结果',mdtable(rows),
        '## 三、固定阶段与种子',mdtable(pd.DataFrame(stage)),mdtable(seed),
        '仅O2的三个指定数据集覆盖三种子，C1、O1、前六站O2、RealBlock为单种子候选比较。std为样本标准差，n=1时为空。固定第4轮仅用于诊断，不替换主检查点或按测试择优。',
        '## 四、结构与初始化',mdtable(pd.DataFrame(ratios+orr)),mdtable(initial),mdtable(st),mdtable(rain),mdtable(masses),
        '谱分组只决定原型P的初值；E、门控和其他初始参数均与原模型相同。后续P/E可学习且保留Top-m重叠。实际初始软分配不一定等于谱硬分组，分组一致率已报告。关系参数压缩不等于整个模型或协同模块压缩。全部RAIN门控和簇质量均保留。',
        '## 五、原K1—K7口径的探索性对照',mdtable(vd),mdtable(pd.DataFrame(cp)),
        'K1、K2未改变模型，复用原结果。K5三个66通道单元均要求误差退化≤1%；K6沿用原参照，额外17单元对M2健康指标另列。K7区分故障预测和重构，不以较大点估计替代显著性。原15项主检验与原K裁定已从误差账本复算一致。',
        '## 六、协议、建议与边界',
        '唯一方法改动为谱分组中心初始化P。图仅取训练段绝对相关矩阵并去自环；float64归一化谱嵌入、KMeans20次初始化、任务种子固定。簇数、32维通道嵌入、16维恢复编码、温度0.2、Top-m、结构先验、卷积、主干、热启动、损失、轮数与早停全部继承。',
        '10000次、384原始时间步配对循环移动块Bootstrap，直接复用原索引；同数据集场景跨模型及种子共享时间块。它反映当前数据与已训练种子条件下的时间采样不确定性，不等于训练种子总体推断。',
        '这是在已观察原实验后提出的初始化探索，后六站也不是新未见数据。结果不追溯修改原106项确认结论。无论建议是否积极，模型及论文主线均不自动切换；局部改善、持平或负收益完整保留。',
        f'训练批次执行耗时 {runtime["execution_seconds"]/60:.2f} 分钟；完整墙钟及最终保护目录核验见终审核验。']
    report=HERE/'谱聚类初始化_17单元比较报告.md';report.write_text('\n\n'.join(text),encoding='utf-8')
    write_json(OUT/'report_audit.json',dict(report_sha256=digest(report),original_statistics_reproduced=True,bootstrap_indices_reused=True,
        inference_performed=False,new_tasks=17,diagnostics=17,old_reused_tasks=106,primary_family=2,candidate_family=15))
    print('REPORT_READY',decision,flush=True)

if __name__=='__main__':main()
