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
def key(dataset,scenario,model):return f'{dataset}__{scenario}__H96__seed2021__{model}'
def reserve(tag,phase,job):
    p=OUT/'registry'/f'{tag}.{phase}.json'
    with p.open('x',encoding='utf-8') as f:
        json.dump(dict(status='started',phase=phase,pid=os.getpid(),start_unix=time.time(),**job),f,ensure_ascii=False,indent=2)
        f.flush();os.fsync(f.fileno())
    return p
def matrix():
    tasks={}
    def add(group,d,s,models):
        for m in models:
            tag=key(d,s,m)
            if tag not in tasks:tasks[tag]=dict(key=tag,dataset=d,scenario=s,model=m,H=96,seed=2021,task_groups=[])
            tasks[tag]['task_groups'].append(group)
    for d in ['ETTh1','AQShunyi','Weather']:
        add('A3',d,'C1',['B1_DUET_ffill','S3_ClipOnly','S3_AlignOnly','S3_Base'])
    for d in ['AQShunyi','Weather','AQBeijing66','AQBeijing_Heldout66']:
        add('A1',d,'O2',['S3_Base','B2_DUET_MaskAug','B3_Impute_Linear_DUET','B3_Impute_CrossRidge_DUET','ChannelTokenFormer','S4_Cluster_Full'])
    for d in ['Weather','AQBeijing66','AQBeijing_Heldout66']:
        add('A2',d,'O2',['A0_SlowBase_Only','A1_LinearLOO','A2_Dense_Exact','A3_LowRank_PlusConv','A4_Cluster_Hard','A5_Cluster_Random','S4_Cluster_Full'])
    add('A4','AQBeijing_Heldout66','RealBlock',['S3_Base','B2_DUET_MaskAug','B3_Impute_CrossRidge_DUET','S4_Cluster_Full'])
    assert len(tasks)==58
    return tasks
def source_manifest():
    return {p.relative_to(HERE).as_posix():digest(p) for p in HERE.rglob('*.py') if 'runs' not in p.relative_to(HERE).parts}
def integrity():
    session=json.loads((HERE/'session.json').read_text(encoding='utf-8'))
    before=json.loads((HERE/'protected_before.json').read_text(encoding='utf-8'))
    after={p.relative_to(ROOT).as_posix():digest(p) for d in session['protected'] for p in (ROOT/d).rglob('*') if p.is_file()}
    changed=[p for p in before if p in after and after[p]!=before[p]]
    result=dict(unchanged=before==after,files=len(after),changed=changed,added=sorted(after.keys()-before.keys()),removed=sorted(before.keys()-after.keys()))
    write_json(OUT/'audit/protected_final.json',result)
    return result
