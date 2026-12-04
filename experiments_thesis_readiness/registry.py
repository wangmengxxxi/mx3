"""Persistent unique-key registry. Exclusive reservations survive any crash."""
import json,os,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
OUT=HERE/'runs'
def write_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def key(dataset,scenario,H,seed,model):return f'{dataset}__{scenario}__H{H}__seed{seed}__{model}'
def reserve(tag,phase,info):
    path=OUT/'registry'/f'{tag}.{phase}.json'
    with path.open('x',encoding='utf-8') as f:
        json.dump(dict(status='started',phase=phase,key=tag,pid=os.getpid(),**info),f,ensure_ascii=False,indent=2)
        f.flush();os.fsync(f.fileno())
    return path
def matrix():
    external=['DLinear','PatchTST','iTransformer','Crossformer']
    main=['DUET_ffill','S3_Base','S4_Cluster_Full']
    ladder=['DUET_ffill','S3_Base','S4_LinearLOO_NoCluster','S4_Dense_NoGate','S4_Dense_Gated','S4_Cluster_Full']
    tasks={}
    def register(section,d,s,h,seed,models):
        for m in models:
            tag=key(d,s,h,seed,m)
            if tag not in tasks:tasks[tag]=dict(dataset=d,scenario=s,H=h,seed=seed,model=m,sections=[])
            tasks[tag]['sections'].append(section)
    for d in ['ETTh1','AQShunyi','Weather']:
        for s in ['C1','O2']:register(1,d,s,96,2021,external+main)
    for d,s in [('AQBeijing66','O1'),('AQBeijing66','O2'),('AQShunyi','O2'),('Weather','O2')]:register(2,d,s,96,2021,ladder)
    for d in ['ETTh1','AQShunyi']:
        for s in ['C1','O2']:
            for h in [96,192,336]:register(3,d,s,h,2021,['DUET_ffill','PatchTST','iTransformer','S3_Base','S4_Cluster_Full'])
    for d in ['ETTh1','AQShunyi','Weather']:
        for s in ['C1','O2']:
            for seed in [2021,2022,2023]:register(4,d,s,96,seed,main)
    assert len(tasks)==136,len(tasks)
    return tasks
