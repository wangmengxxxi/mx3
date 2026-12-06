import os,json,hashlib,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'runs'
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def key(dataset,scenario,seed,model):return f'{dataset}__{scenario}__H96__seed{seed}__{model}'
def reserve(tag,phase,job):
    p=OUT/'registry'/f'{tag}.{phase}.json'
    with p.open('x',encoding='utf-8') as f:
        json.dump(dict(status='started',phase=phase,pid=os.getpid(),start_unix=time.time(),**job),f,ensure_ascii=False,indent=2)
        f.flush();os.fsync(f.fileno())
    return p
def source_manifest():
    return {p.relative_to(HERE).as_posix():digest(p) for p in HERE.rglob('*.py') if 'runs' not in p.relative_to(HERE).parts}

def matrix():
    tasks={}
    def add(group,d,s,seed,models):
        for m in models:
            tag=key(d,s,seed,m);assert tag not in tasks,tag
            tasks[tag]=dict(key=tag,dataset=d,scenario=s,seed=seed,model=m,H=96,group=group,diagnostic=False)
    core=['M1_Ch3_Clip','B2_Fair_MaskAug','M2_Ch3_SlowBase','B3_CrossRidge_DUET','ChannelTokenFormer','M4_Cluster_Full']
    for d in ['ETTh1','AQShunyi','Weather']:
        for seed in [2021,2022,2023]:
            add('T1',d,'C1',seed,['M0_DUET_ffill','M1_Ch3_Clip','M2_Ch3_SlowBase'])
            if seed==2021:add('T1',d,'C1',seed,['M4_Cluster_Full'])
    for d in ['AQShunyi','Weather','AQBeijing_Heldout66']:add('T2',d,'O1',2021,core)
    for d in ['AQShunyi','Weather','AQBeijing_Heldout66']:add('T3a',d,'O2',2021,core)
    for d in ['Weather','AQBeijing_Heldout66']:add('T3b',d,'O2',2021,['M4_Dense_Exact','M4_Cluster_Hard'])
    add('T3b','AQBeijing66','O2',2021,['M1_Ch3_Clip','M2_Ch3_SlowBase','M4_Dense_Exact','M4_Cluster_Hard','M4_Cluster_Full'])
    for d in ['AQShunyi','Weather','AQBeijing_Heldout66']:
        for seed in [2022,2023]:add('T3c',d,'O2',seed,['M1_Ch3_Clip','M2_Ch3_SlowBase','B3_CrossRidge_DUET','M4_Cluster_Full'])
    add('T4','AQBeijing_Heldout66','RealBlock',2021,['M1_Ch3_Clip','B2_Fair_MaskAug','M2_Ch3_SlowBase','B3_CrossRidge_DUET','M4_Dense_Exact','M4_Cluster_Hard','M4_Cluster_Full'])
    for j in tasks.values():
        j['diagnostic']=j['model'] in ['M2_Ch3_SlowBase','M4_Cluster_Full'] and key(j['dataset'],j['scenario'],j['seed'],'M4_Cluster_Full') in tasks
    assert len(tasks)==106 and sum(j['diagnostic'] for j in tasks.values())==34
    return tasks

def primary_family():
    ds=['AQShunyi','Weather','AQBeijing_Heldout66'];c1=[(d,'C1',s) for d in ['ETTh1','AQShunyi','Weather'] for s in [2021,2022,2023]]
    six=[(d,s,2021) for s in ['O1','O2'] for d in ds];nine=[(d,'O2',s) for d in ds for s in [2021,2022,2023]]
    o1=[(d,'O1',2021) for d in ds];real=[('AQBeijing_Heldout66','RealBlock',2021)];rows=[]
    def add(id,k,cells,t,b,metric):rows.append(dict(id=id,criterion=k,cells=cells,target=t,baseline=b,metric=metric))
    for m in ['M1_Ch3_Clip','M2_Ch3_SlowBase']:add('K1_'+m,'K1',c1,m,'M0_DUET_ffill','mse')
    for name,cells in [('six',six),('nine',nine)]:add('K2_'+name,'K2',cells,'M2_Ch3_SlowBase','M1_Ch3_Clip','fault_mse')
    for name,cells in [('O1',o1),('O2',nine),('RealBlock',real)]:add('K3_'+name,'K3',cells,'M4_Cluster_Full','M2_Ch3_SlowBase','fault_mse')
    for name,cells,base in [('ridge_six',six,'B3_CrossRidge_DUET'),('ridge_nine',nine,'B3_CrossRidge_DUET'),('ctf_six',six,'ChannelTokenFormer')]:
        for metric in ['mse','fault_mse']:add('K4_'+name+'_'+metric,'K4',cells,'M4_Cluster_Full',base,metric)
    for metric in ['fault_mse','reconstruction_mse']:add('K7_'+metric,'K7',real,'M4_Cluster_Full','B3_CrossRidge_DUET',metric)
    assert len(rows)==15 and 15*2/10001<.05
    return rows
def integrity():
    session=json.loads((HERE/'session.json').read_text(encoding='utf-8'))
    before=json.loads((HERE/'protected_before.json').read_text(encoding='utf-8'))
    after={p.relative_to(ROOT).as_posix():digest(p) for d in session['protected'] for p in (ROOT/d).rglob('*') if p.is_file()}
    changed=[p for p in before if p in after and after[p]!=before[p]]
    result=dict(unchanged=before==after,files=len(after),changed=changed,added=sorted(after.keys()-before.keys()),removed=sorted(before.keys()-after.keys()))
    write_json(OUT/'audit/protected_final.json',result)
    return result
