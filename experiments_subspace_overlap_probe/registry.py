import os,json,hashlib,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'experiments_option1_confirm'
CANDIDATE='M4_Subspace_Full'
HARD='M4_Subspace_Hard'
CAPACITY='M4_CapacityPool_Full'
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
    old=json.loads((BASE/'runs/matrix.json').read_text(encoding='utf-8'));tasks={}
    for original,candidate in [('M4_Cluster_Full',CANDIDATE),('M4_Cluster_Hard',HARD),('M4_Cluster_Hard',CAPACITY)]:
        for job in old.values():
            if job['model']!=original:continue
            j=dict(job);j.update(model=candidate,group='subspace_overlap_probe',diagnostic=candidate==CANDIDATE)
            j['key']=key(j['dataset'],j['scenario'],j['seed'],candidate);tasks[j['key']]=j
    assert len(tasks)==25 and sum(j['diagnostic'] for j in tasks.values())==17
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
