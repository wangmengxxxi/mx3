import os,json,hashlib,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'runs';BASE=ROOT/'experiments_option1_confirm'
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def key(dataset,scenario,seed,model):return f'{dataset}__{scenario}__H96__seed{seed}__{model}'
def reserve(tag,phase,job):
    p=OUT/'registry'/f'{tag}.{phase}.json'
    with p.open('x',encoding='utf-8') as f:
        json.dump(dict(status='started',phase=phase,pid=os.getpid(),start_unix=time.time(),**job),f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    return p
STRUCTURE=[('Weather','O2',2021),('AQBeijing66','O2',2021),('AQBeijing_Heldout66','O2',2021),('AQBeijing_Heldout66','RealBlock',2021)]
SEVEN=[(d,'O2',s) for d in ['AQBeijing66','AQBeijing_Heldout66'] for s in [2021,2022,2023]]+[('AQBeijing_Heldout66','RealBlock',2021)]
ALLCELLS=SEVEN+[('Weather','O2',2021)]
def matrix():
    tasks={}
    def add(cell,models,group):
        for m in models:
            d,s,seed=cell;t=key(*cell,m);assert t not in tasks
            tasks[t]=dict(key=t,dataset=d,scenario=s,seed=seed,model=m,H=96,group=group,diagnostic=m!='M1_Ch3_Clip')
    for s in [2022,2023]:add(('AQBeijing66','O2',s),['M1_Ch3_Clip','M2_Ch3_SlowBase'],'prerequisite')
    for c in STRUCTURE:add(c,['M4_Dense_Exact','M4_Cluster_Hard','M4_Cluster_Full'],'structure')
    for d in ['AQBeijing66','AQBeijing_Heldout66']:
        for s in [2022,2023]:add((d,'O2',s),['M4_Dense_Exact','M4_Cluster_Full'],'robustness')
    assert len(tasks)==24
    return tasks
def primary_family():
    f=[]
    def add(id,cells,baseline,metric,threshold=0.,alternative='less'):
        f.append(dict(id=id,cells=cells,target='M4_Cluster_Full',baseline=baseline,metric=metric,threshold=threshold,alternative=alternative))
    front=[('AQBeijing66','O2',2021)]
    add('F1_old_mse',front,'old:M4_Cluster_Full','mse')
    add('F1_dense_mse_NI',front,'M4_Dense_Exact','mse',.015)
    add('F2_mse_NI',SEVEN,'M4_Dense_Exact','mse',.01)
    for m in ['fault_mse','healthy_mse']:add('F2_'+m,SEVEN,'M4_Dense_Exact',m,alternative='two-sided')
    for m in ['fault_mse','mse']:add('F3_'+m,ALLCELLS,'M2_Ch3_SlowBase',m)
    add('F4_healthy_NI',ALLCELLS,'M2_Ch3_SlowBase','healthy_mse',.005)
    add('F5_fault',STRUCTURE,'M4_Cluster_Hard','fault_mse')
    assert len(f)==9
    return f
def source_manifest():
    names=['registry.py','models.py','inherited_models.py','data.py','protocol.py','augmentation.py','ctf_adapter.py','legacy_runner.py','run_experiment.py','gates.py']
    return {n:digest(HERE/n) for n in names}|{p.relative_to(HERE).as_posix():digest(p) for p in (HERE/'vendor').rglob('*.py')}
def integrity():
    session=json.loads((HERE/'session.json').read_text(encoding='utf-8'));before=json.loads((HERE/'protected_before.json').read_text(encoding='utf-8'))
    after={p.relative_to(ROOT).as_posix():digest(p) for d in session['protected'] for p in (ROOT/d).rglob('*') if p.is_file()}
    result=dict(unchanged=before==after,files=len(after),changed=[p for p in before if p in after and before[p]!=after[p]],added=sorted(after.keys()-before.keys()),removed=sorted(before.keys()-after.keys()))
    write_json(HERE/'protected_after.json',after);write_json(OUT/'audit/protected_final.json',result);return result
def locked_source(cell,model):
    tag=key(*cell,model);directory=OUT if cell[0]=='AQBeijing66' and cell[2] in [2022,2023] and model in ['M1_Ch3_Clip','M2_Ch3_SlowBase'] else BASE/'runs'
    tr=json.loads((directory/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'));te=json.loads((directory/'registry'/f'{tag}.test.json').read_text(encoding='utf-8'))
    assert tr['status']=='locked' and te['status']=='complete' and tr['train_count']==te['test_passes']==1
    for p,h in [(directory/'cache'/f'{tag}.pt',tr['checkpoint_sha256']),(directory/'scores'/f'{tag}.csv',te['score_sha256']),(directory/'scores'/f'{tag}.channels.csv',te['channel_score_sha256'])]:assert digest(p)==h,str(p)
    return directory,tr,te
