"""V3 cached-weight validation selection, then locked single test evaluation.

Never trains or writes any backbone. All six validation selections finish and
selection_lock.json is saved before the first test forecast or test score.
"""
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from core import Backbone,Adapter,ffill,SEED,H,L
from core_v3 import OnlineV3,CompactAdapter,encode,feedback
from run_probe import load

BASE=Path(__file__).resolve().parent;OUT=BASE/'runs_v3';V2=BASE/'runs_v2'
KINDS=['TTA_Naive_K1','TTA_Robust_K1','TTA_Cluster_Full']
CELLS=[(d,s) for d in ('ETTh1','Weather','AQShunyi') for s in ('C1','C2')]
GRID=[(lr,a) for lr in (5e-5,1.5e-4,4e-4) for a in (.001,.01,.05)]+[(0.0,.05)]

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def log(name,row):
    with (OUT/'logs'/name).open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')

def model(dataset,scenario,kind,n,device):
    path=V2/'cache'/f'{dataset}_{scenario}_{kind}.pt'
    result=Backbone(n,512).to(device)
    result.load_state_dict(torch.load(path,map_location=device,weights_only=True))
    result.eval().requires_grad_(False);result.zero_grad(set_to_none=True)
    return result

def centers(dataset,scenario,device):
    records=[json.loads(s) for s in (V2/'logs'/'prototypes.jsonl').read_text(encoding='utf-8').splitlines()]
    return torch.tensor(next(r['centers'] for r in records if r['dataset']==dataset and r['scenario']==scenario),device=device)

@torch.no_grad()
def extract(base,obs,mask,start,stop):
    # Same batch=1 RNG semantics as v2 static test, including Gumbel channel mask.
    origins=list(range(start,stop-H+1,2))
    needed=sorted(set(origins+[s-96-24*i for s in origins[::12] for i in range(6)]+
                      [s-24 for s in origins[::12]]))
    assert min(needed)>=L and max(needed)<stop
    all_entries={}
    for s in needed:all_entries[s]=encode(base,obs[:s],mask[:s],s)
    packs={}
    for t in origins[::12]:packs[t]=feedback(obs[:t],mask[:t],t,all_entries)
    return origins,all_entries,packs

def stream(kind,lr,anchor,n,c,origins,entries,packs,labels,dates=None):
    torch.manual_seed(SEED)
    arm=OnlineV3(512,n,c,kind,lr,anchor)
    total=np.zeros(3);rows=[];acts=[]
    for index in range(0,len(origins),12):
        t=origins[index];arm.update(packs[t])
        portion=origins[index:index+12]
        entry=[torch.cat([entries[s][j] for s in portion]) for j in range(4)]
        pred,u=arm.predict(entry)
        ids=torch.tensor(portion,device=pred.device)[:,None]+torch.arange(H,device=pred.device)
        target=labels[ids];valid=target.isfinite()
        residual=torch.where(valid,pred-target,0)
        se=residual.square().sum((1,2));ae=residual.abs().sum((1,2));count=valid.sum((1,2))
        stats=torch.stack([se,ae,count],1).double().cpu().numpy()
        for s,values in zip(portion,stats):
            total+=values
            if dates is not None:
                rows.append(dict(model=kind,origin=s,date=str(dates.iloc[s]),squared_error=values[0],
                    absolute_error=values[1],count=int(values[2]),window_mse=values[0]/values[2],
                    cumulative_mse=total[0]/total[2]))
        if dates is not None and kind=='TTA_Cluster_Full':
            for s,weights in zip(portion,u.cpu().tolist()):
                date=dates.iloc[s]
                acts.append(dict(origin=s,date=str(date),hour=date.hour,month=date.month,
                                 **{f'cluster_{k}':v for k,v in enumerate(weights)}))
    assert all(r['target_end']<=r['t'] for r in arm.audit)
    return dict(mse=total[0]/total[2],mae=total[1]/total[2],scored_points=int(total[2]),
                scored_origins=len(origins),updates=arm.updates),rows,acts,arm

def select_all(device):
    selections=[];trials=[]
    for dataset,scenario in CELLS:
        d=load(dataset,scenario,device);n=len(d['columns']);start=d['train_end'];stop=d['val_end']
        # Delete every test value from the data handed to extraction and selection.
        obs=d['obs'][:stop].clone();mask=d['mask'][:stop].clone();labels=d['clean'][:stop].clone()
        del d['obs'],d['mask'],d['clean']
        b=model(dataset,scenario,'S3_Base',n,device);c=centers(dataset,scenario,device)
        started=time.perf_counter();origins,entries,packs=extract(b,obs,mask,start,stop)
        for kind in KINDS:
            best=None
            for lr,anchor in GRID:
                metrics,_,_,_=stream(kind,lr,anchor,n,c,origins,entries,packs,labels)
                row=dict(dataset=dataset,scenario=scenario,model=kind,lr=lr,anchor_global=anchor,
                         anchor_cluster=3*anchor,**metrics)
                trials.append(row);log('validation_trials.jsonl',row)
                if best is None or row['mse']<best['mse']:best=row
            selections.append(best)
            print('SELECTED '+json.dumps(best),flush=True)
        log('phase_audit.jsonl',dict(phase='validation',dataset=dataset,scenario=scenario,
            allowed_stop=stop,max_forecast_target_end=origins[-1]+H,max_prediction_origin=max(entries),
            selected_without_test=True,seconds=time.perf_counter()-started))
        del b,entries,packs,obs,mask,labels
    pd.DataFrame(trials).to_csv(OUT/'tables'/'validation_grid.csv',index=False)
    pd.DataFrame(selections).to_csv(OUT/'tables'/'selected_hyperparameters.csv',index=False)
    lock=dict(locked_utc=pd.Timestamp.now(tz='UTC').isoformat(),grid=GRID,selections=selections,
              rule='minimum validation stream MSE; ties retain fixed grid order',test_evaluations_before_lock=0)
    (OUT/'logs'/'selection_lock.json').write_text(json.dumps(lock,indent=2),encoding='utf-8')
    return selections

@torch.no_grad()
def static_test(models,d,origins,entries,dataset,scenario,reference):
    stats={name:np.zeros(3) for name in models};rows=[];metrics=[]
    for t in origins:
        obs,mask=d['obs'][:t],d['mask'][:t]
        predictions={'S3_Base':entries[t][0]}
        predictions['B0']=models['B0'](obs[-L:][None])[0]
        predictions['B1']=models['B1'](ffill(obs[-L:][None],mask[-L:][None]))[0]
        target=d['clean'][t:t+H][None];valid=target.isfinite()
        for kind,pred in predictions.items():
            r=pred[valid]-target[valid]
            se=r.square().sum().item();ae=r.abs().sum().item();count=r.numel()
            stats[kind]+=[se,ae,count]
            rows.append(dict(dataset=dataset,scenario=scenario,model=kind,origin=t,date=str(d['dates'].iloc[t]),
                squared_error=se,absolute_error=ae,count=count,window_mse=se/count,
                cumulative_mse=stats[kind][0]/stats[kind][2]))
    for kind,(se,ae,count) in stats.items():
        ref=next(r for r in reference if r['dataset']==dataset and r['scenario']==scenario and r['model']==kind)
        # Literal decimal strings must agree with original CSV, not only tolerance.
        assert str(se/count)==ref['mse'],(dataset,scenario,kind,se/count,ref['mse'])
        assert str(ae/count)==ref['mae']
        metrics.append(dict(dataset=dataset,scenario=scenario,model=kind,mse=ref['mse'],mae=ref['mae'],
            scored_points=int(count),scored_origins=len(origins),updates=0))
        log('baseline_identity.jsonl',dict(dataset=dataset,scenario=scenario,model=kind,
            mse_literal=ref['mse'],mae_literal=ref['mae'],exact_csv_string_match=True))
    return metrics,rows

def test_all(device,selections):
    lock_hash=sha(OUT/'logs'/'selection_lock.json')
    with (V2/'tables'/'metrics.csv').open(newline='',encoding='utf-8') as f:reference=list(csv.DictReader(f))
    all_metrics=[];all_rows=[];all_acts=[]
    for dataset,scenario in CELLS:
        assert sha(OUT/'logs'/'selection_lock.json')==lock_hash
        d=load(dataset,scenario,device);n=len(d['columns'])
        models={kind:model(dataset,scenario,kind,n,device) for kind in ('B0','B1','S3_Base')}
        c=centers(dataset,scenario,device)
        origins,entries,packs=extract(models['S3_Base'],d['obs'],d['mask'],d['val_end'],len(d['obs']))
        metrics,rows=static_test(models,d,origins,entries,dataset,scenario,reference)
        all_metrics+=metrics;all_rows+=rows
        for kind in KINDS:
            choice=next(r for r in selections if r['dataset']==dataset and r['scenario']==scenario and r['model']==kind)
            m,rows,acts,arm=stream(kind,choice['lr'],choice['anchor_global'],n,c,origins,entries,packs,d['clean'],d['dates'])
            all_metrics.append(dict(dataset=dataset,scenario=scenario,model=kind,**m))
            all_rows.extend(dict(dataset=dataset,scenario=scenario,**r) for r in rows)
            all_acts.extend(dict(dataset=dataset,scenario=scenario,**r) for r in acts)
            log('test_audit.jsonl',dict(dataset=dataset,scenario=scenario,model=kind,updates=arm.updates,
                feedback_samples=len(arm.audit),max_target_end_minus_t=max(r['target_end']-r['t'] for r in arm.audit),
                selection_lock_sha256=lock_hash,lr=choice['lr'],anchor_global=choice['anchor_global'],test_runs=1))
        pd.DataFrame(all_metrics).to_csv(OUT/'tables'/'metrics.csv',index=False)
        pd.DataFrame(all_rows).to_csv(OUT/'tables'/'rolling_errors.csv',index=False)
        pd.DataFrame(all_acts).to_csv(OUT/'tables'/'activations.csv',index=False)
        print('TEST COMPLETE '+dataset+' '+scenario,flush=True)
        del models,entries,packs,d

def main():
    for folder in ('logs','tables','figures'):(OUT/folder).mkdir(parents=True,exist_ok=True)
    assert not (OUT/'logs'/'run_config.json').exists(),'Use fresh output; never rerun/select on test results'
    gate=json.loads((OUT/'logs'/'causality.json').read_text());assert gate['passed']
    torch.set_num_threads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    paths=sorted((V2/'cache').glob('*.pt'));assert len(paths)==18
    hashes={p.name:sha(p) for p in paths}
    config=dict(started_utc=pd.Timestamp.now(tz='UTC').isoformat(),weight_sha256=hashes,
        device=str(device),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else None,
        width=512,seed=SEED,update_every=24,optimizer_steps=1,grid=GRID,
        parameter_counts={str(n):dict(v2=sum(p.numel() for p in Adapter(512,n).parameters()),
            v3=sum(p.numel() for p in CompactAdapter(512,n).parameters())) for n in (7,11,21)})
    (OUT/'logs'/'run_config.json').write_text(json.dumps(config,indent=2))
    selections=select_all(device)
    test_all(device,selections)
    assert all(sha(p)==hashes[p.name] for p in paths)
    config.update(completed_utc=pd.Timestamp.now(tz='UTC').isoformat(),all_18_weights_unchanged=True)
    (OUT/'logs'/'run_config.json').write_text(json.dumps(config,indent=2))

if __name__=='__main__':main()
