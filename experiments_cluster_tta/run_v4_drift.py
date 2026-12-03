"""Natural chronological seasonal splits; all validation locks precede any test."""
import csv
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.cluster import KMeans
from core import ROOT,Backbone,ffill,repair,SEED,H,L
from core_v4 import OnlineV4,DynamicPrototypes,descriptor_v4,encode_v4,feedback_v4
import run_probe as offline

BASE=Path(__file__).resolve().parent;OUT=BASE/'runs_v4_drift'
SPLITS={'ETTh1':(2880,3600,12240,2),'ETTh2':(2880,3600,12240,2),
        'AQShunyi':(4320,5400,14040,2),'Weather':(17280,21600,47520,4)}
CELLS=[(d,s) for d in SPLITS for s in ('C1','C2')]
KINDS=['TTA_Naive_K1','TTA_Robust_K1','TTA_Cluster_Full']
GRID=[(lr,a) for lr in (.0003,.001,.003) for a in (.0001,.001,.01)]+[(0.0,.01)]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def log(name,row):
    with (OUT/'logs'/name).open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')

def load_v4(name,scenario,device,limit=None):
    te,ve,end,stride=SPLITS[name]
    source=ROOT/'datasets'/'raw_csv'/('AQShunyi_with_real_NaN.csv' if name=='AQShunyi' else name+'.csv')
    frame=pd.read_csv(source,nrows=end);dates=pd.to_datetime(frame.pop('date'))
    assert len(frame)==end and dates.is_monotonic_increasing
    raw=frame.to_numpy(dtype=np.float32)
    mean=np.nanmean(raw[:te],0);scale=np.maximum(np.nanstd(raw[:te],0),1e-6)
    values=(raw-mean)/scale;native=np.isfinite(values)
    rng=np.random.default_rng(SEED)
    # Same RNG consumption and corruption rules as run_probe.load, full assigned end.
    rng.choice(values.shape[1],max(1,round(.3*values.shape[1])),replace=False)
    obs=np.nan_to_num(values,nan=0);mask=native.copy()
    if scenario=='C1':
        mask&=rng.random(values.shape)>=.3;draw=rng.random(values.shape)
        obs+=4*((draw<.04).astype(np.float32)-(draw>=.96).astype(np.float32))
        corruption=dict(spike_probability=.08)
    else:
        blocked,blocks=offline.block_outages(end,values.shape[1],rng)
        mask&=~blocked & ~(rng.random(values.shape)<.05);draw=rng.random(values.shape)
        obs+=4*((draw<.01).astype(np.float32)-(draw>=.99).astype(np.float32))
        corruption=dict(block_rate=float(blocked.mean()),blocks=len(blocks),spike_probability=.02)
    obs[~mask]=0;stop=end if limit is None else limit
    assert stop<=end
    return dict(clean=torch.tensor(values[:stop],device=device),obs=torch.tensor(obs[:stop],device=device),
        mask=torch.tensor(mask[:stop],device=device),dates=dates[:stop],columns=list(frame.columns),
        train_end=te,val_end=ve,test_end=end,stride=stride,source_sha256=sha(source),
        mean=mean.tolist(),scale=scale.tolist(),native_missing=int((~native).sum()),corruption=corruption)

def model(dataset,scenario,kind,n,device):
    result=Backbone(n,512).to(device)
    result.load_state_dict(torch.load(OUT/'cache'/f'{dataset}_{scenario}_{kind}.pt',map_location=device,weights_only=True))
    result.eval().requires_grad_(False);result.zero_grad(set_to_none=True)
    return result

@torch.no_grad()
def fit_prototypes(base,d):
    desc=[]
    ids=torch.arange(L,d['train_end']-H+1,16,device=d['obs'].device)
    for batch in ids.split(64):
        x,_=repair(offline.windows(d['obs'],batch),offline.windows(d['mask'],batch))
        _,feat,_,_=base(x);desc.append(descriptor_v4(x,feat).cpu().numpy())
    g=np.concatenate(desc)
    km=KMeans(n_clusters=3,random_state=SEED,n_init=10).fit(g)
    centers=F.normalize(torch.tensor(km.cluster_centers_,device=d['obs'].device),dim=-1)
    similarities=torch.tensor(g,device=centers.device)@centers.T
    tau=float(torch.quantile(similarities.max(1).values,.05))
    return centers,tau,dict(centers=centers.cpu().tolist(),tau_new=tau,train_descriptor_count=len(g),
        descriptor_block_norms=[.7071,.7071],kmeans_inertia=float(km.inertia_),train_max_origin=int(ids.max()))

@torch.no_grad()
def extract(base,obs,mask,start,stop,stride,update_every,centers,tau):
    assert len(obs)==len(mask)==stop
    origins=list(range(start,stop-H+1,stride));event_origins=origins[::update_every//stride]
    needed=sorted(set(origins+[t-H-24*i for t in event_origins for i in range(6)]+[t-24 for t in event_origins]))
    entries={}
    for s in needed:entries[s]=encode_v4(base,obs[:s],mask[:s],s)
    router=DynamicPrototypes(centers,tau);routes=[];pack_routes={};packs={};states=[]
    for t in origins:
        u=router.observe(entries[t][-1],t);routes.append(u)
        if t in event_origins:
            packs[t]=feedback_v4(obs[:t],mask[:t],t,entries)
            # Read-only replay routing against current (<t) prototype state. No time rewind EMA.
            pack_routes[t]=router.route(packs[t][4])
        states.append(int(router.initialized.sum()))
    route=torch.cat(routes)
    return dict(origins=origins,entries=entries,packs=packs,pack_routes=pack_routes,route=route,
        prototype_events=router.events,active_counts=states,final_centers=router.centers.cpu().tolist(),
        update_every=update_every,stride=stride)

def stream(kind,lr,anchor,n,centers,tau,cache,labels,dates=None):
    torch.manual_seed(SEED);arm=OnlineV4(512,n,centers,tau,kind,lr,anchor)
    origins=cache['origins'];chunk=cache['update_every']//cache['stride']
    total=np.zeros(3);rows=[];acts=[]
    for i in range(0,len(origins),chunk):
        t=origins[i];arm.update(cache['packs'][t],cache['pack_routes'][t])
        part=origins[i:i+chunk]
        e=[torch.cat([cache['entries'][s][j] for s in part]) for j in range(5)]
        u=cache['route'][i:i+chunk]
        pred=arm.predict(e,u)
        ids=torch.tensor(part,device=labels.device)[:,None]+torch.arange(H,device=labels.device)
        target=labels[ids];valid=target.isfinite()
        residual=torch.where(valid,pred-target,0)
        stats=torch.stack([residual.square().sum((1,2)),residual.abs().sum((1,2)),valid.sum((1,2))],1).double().cpu().numpy()
        for s,values in zip(part,stats):
            assert values[2]>0
            total+=values
            if dates is not None:rows.append(dict(model=kind,origin=s,date=str(dates.iloc[s]),
                squared_error=values[0],absolute_error=values[1],count=int(values[2]),
                window_mse=values[0]/values[2],cumulative_mse=total[0]/total[2]))
    if dates is not None and kind=='TTA_Cluster_Full':
        for t,u,num_active in zip(origins,cache['route'].cpu().tolist(),cache['active_counts']):
            date=dates.iloc[t];acts.append(dict(origin=t,date=str(date),month=date.month,year=date.year,
                active_slots=num_active,**{f'cluster_{k}':v for k,v in enumerate(u)}))
    assert all(r['target_end']<=r['t'] for r in arm.audit)
    return dict(mse=total[0]/total[2],mae=total[1]/total[2],scored_points=int(total[2]),
        scored_origins=len(origins),updates=arm.updates,update_events=arm.events),rows,acts,arm

def train_select_all(device):
    choices=[];trials=[];proto={}
    offline.OUT=OUT
    for dataset,scenario in CELLS:
        te,ve,end,stride=SPLITS[dataset]
        d=load_v4(dataset,scenario,device,limit=ve)
        log('data.jsonl',dict(dataset=dataset,scenario=scenario,**{k:v for k,v in d.items()
            if k not in ('obs','clean','mask','dates')},first_date=str(d['dates'].iloc[0]),val_last=str(d['dates'].iloc[-1])))
        args=SimpleNamespace(train_stride=stride,val_stride=stride,width=512,batch_size=64,epochs=15,patience=4)
        models={kind:offline.train(d,dataset,scenario,kind,args) for kind in ('B0','B1','S3_Base')}
        c,tau,info=fit_prototypes(models['S3_Base'],d);proto[(dataset,scenario)]=info
        log('prototypes.jsonl',dict(dataset=dataset,scenario=scenario,**info))
        every=48 if dataset=='Weather' else 24
        cache=extract(models['S3_Base'],d['obs'],d['mask'],te,ve,stride,every,c,tau)
        log('validation_prototype_trace.jsonl',dict(dataset=dataset,scenario=scenario,
            events=cache['prototype_events'],final_centers=cache['final_centers']))
        for kind in KINDS:
            best=None
            for lr,anchor in GRID:
                m,_,_,_=stream(kind,lr,anchor,len(d['columns']),c,tau,cache,d['clean'])
                row=dict(dataset=dataset,scenario=scenario,model=kind,lr=lr,anchor=anchor,**m)
                trials.append(row);log('validation_trials.jsonl',row)
                if best is None or row['mse']<best['mse']:best=row
            choices.append(best);print('SELECTED '+json.dumps(best),flush=True)
        assert max(cache['origins'])+H<=ve
        del models,d,cache
    pd.DataFrame(choices).to_csv(OUT/'tables'/'selected_hyperparameters.csv',index=False)
    pd.DataFrame(trials).to_csv(OUT/'tables'/'validation_grid.csv',index=False)
    lock=dict(locked_utc=pd.Timestamp.now(tz='UTC').isoformat(),grid=GRID,selections=choices,
        test_runs_before_lock=0,criterion='minimum validation stream MSE, fixed grid tie order')
    (OUT/'logs'/'selection_lock.json').write_text(json.dumps(lock,indent=2))
    return choices,proto

@torch.no_grad()
def static_eval(models,d,cache,dataset,scenario):
    totals={kind:np.zeros(3) for kind in models};rows=[]
    for t in cache['origins']:
        obs,mask=d['obs'][:t],d['mask'][:t]
        pred={'S3_Base':cache['entries'][t][0],'B0':models['B0'](obs[-L:][None])[0],
              'B1':models['B1'](ffill(obs[-L:][None],mask[-L:][None]))[0]}
        target=d['clean'][t:t+H][None];valid=target.isfinite()
        for kind,y in pred.items():
            residual=y[valid]-target[valid]
            values=[residual.square().sum().item(),residual.abs().sum().item(),residual.numel()]
            totals[kind]+=values
            rows.append(dict(dataset=dataset,scenario=scenario,model=kind,origin=t,date=str(d['dates'].iloc[t]),
                squared_error=values[0],absolute_error=values[1],count=values[2],window_mse=values[0]/values[2],
                cumulative_mse=totals[kind][0]/totals[kind][2]))
    metrics=[dict(dataset=dataset,scenario=scenario,model=k,mse=v[0]/v[2],mae=v[1]/v[2],
        scored_points=int(v[2]),scored_origins=len(cache['origins']),updates=0,update_events=0) for k,v in totals.items()]
    return metrics,rows

def test_all(device,choices,protos):
    lock_hash=sha(OUT/'logs'/'selection_lock.json');metrics=[];curves=[];acts=[]
    for dataset,scenario in CELLS:
        assert sha(OUT/'logs'/'selection_lock.json')==lock_hash
        d=load_v4(dataset,scenario,device);n=len(d['columns'])
        models={kind:model(dataset,scenario,kind,n,device) for kind in ('B0','B1','S3_Base')}
        frozen={k:sha(OUT/'cache'/f'{dataset}_{scenario}_{k}.pt') for k in models}
        info=protos[(dataset,scenario)];c=torch.tensor(info['centers'],device=device);tau=info['tau_new']
        every=48 if dataset=='Weather' else 24
        log('test_started.jsonl',dict(dataset=dataset,scenario=scenario,selection_lock_sha256=lock_hash,
            started_utc=pd.Timestamp.now(tz='UTC').isoformat(),test_runs=1))
        cache=extract(models['S3_Base'],d['obs'],d['mask'],d['val_end'],len(d['obs']),d['stride'],every,c,tau)
        log('test_prototype_trace.jsonl',dict(dataset=dataset,scenario=scenario,
            events=cache['prototype_events'],final_centers=cache['final_centers']))
        m,r=static_eval(models,d,cache,dataset,scenario);metrics+=m;curves+=r
        for kind in KINDS:
            choice=next(r for r in choices if r['dataset']==dataset and r['scenario']==scenario and r['model']==kind)
            m,r,a,arm=stream(kind,choice['lr'],choice['anchor'],n,c,tau,cache,d['clean'],d['dates'])
            metrics.append(dict(dataset=dataset,scenario=scenario,model=kind,**m))
            curves.extend(dict(dataset=dataset,scenario=scenario,**row) for row in r)
            acts.extend(dict(dataset=dataset,scenario=scenario,**row) for row in a)
            log('test_audit.jsonl',dict(dataset=dataset,scenario=scenario,model=kind,
                selection_lock_sha256=lock_hash,test_runs=1,updates=arm.updates,events=arm.events,
                max_target_end_minus_t=max(r['target_end']-r['t'] for r in arm.audit)))
        assert all(sha(OUT/'cache'/f'{dataset}_{scenario}_{k}.pt')==v for k,v in frozen.items())
        pd.DataFrame(metrics).to_csv(OUT/'tables'/'metrics.csv',index=False)
        pd.DataFrame(curves).to_csv(OUT/'tables'/'rolling_errors.csv',index=False)
        pd.DataFrame(acts).to_csv(OUT/'tables'/'activations.csv',index=False)
        print('TEST COMPLETE '+dataset+' '+scenario,flush=True)
        del models,d,cache

def main():
    for folder in ('logs','tables','cache','figures'):(OUT/folder).mkdir(parents=True,exist_ok=True)
    assert not (OUT/'logs'/'run_config.json').exists(),'Fresh output required; do not repeat test evaluation'
    gate=json.loads((OUT/'logs'/'causality.json').read_text());assert gate['passed']
    torch.set_num_threads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    config=dict(started_utc=pd.Timestamp.now(tz='UTC').isoformat(),splits=SPLITS,grid=GRID,seed=SEED,
        gpu=torch.cuda.get_device_name(0),epochs=15,patience=4,width=512,batch_size=64,
        synthetic_target_drift=False,backbone_eval_encoding='single-sample fixed RNG, same cache static/online',
        source_sha256={p.name:sha(p) for p in [Path(__file__),BASE/'core_v4.py',BASE/'core.py',BASE/'run_probe.py']})
    (OUT/'logs'/'run_config.json').write_text(json.dumps(config,indent=2))
    choices,protos=train_select_all(device)
    test_all(device,choices,protos)
    config['completed_utc']=pd.Timestamp.now(tz='UTC').isoformat()
    config['weight_sha256']={p.name:sha(p) for p in (OUT/'cache').glob('*.pt')}
    (OUT/'logs'/'run_config.json').write_text(json.dumps(config,indent=2))

if __name__=='__main__':main()
