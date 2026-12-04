"""One training reservation and one test reservation per unique model key."""
import os,sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
import time,json,random,traceback,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from models import ROOT,ForecastModel
from external_models import EXTERNAL,ExternalModel
from data import load_dataset,STRIDES
from protocol import causal_stream
from augmentation import augment
from registry import OUT,HERE,write_json,digest,reserve,matrix,key
from test_readiness_gates import setup

CONFIG=dict(L=96,epochs=15,patience=4,optimizer='Adam',lr=.001,clip=5.,loss='valid-label L1',
    stage1_epochs=[1,2,3,4],stage1_lr=.002,stage1_structure=.05,
    stage2_epochs=list(range(5,13)),stage2_collab_lr=.0008,stage2_base_lr=.00015,stage2_structure=.005,stage2_patience=3,
    s4_epoch0=True,train_val_test_strides=STRIDES,bootstrap_replicates=2000,bootstrap_block_steps=384,
    test='external stateless batch; DUET family singleton predict_causal + fixed fork_rng(seed)',
    stage1_loss='rec + .15*observed_rec + .05*structure',stage2_loss='task + DUET_penalty + .15*rec + .05*alignment + .005*structure',
    s3_loss='task + DUET_penalty + .05*alignment',duet_loss='task + DUET_penalty',external_loss='task')

def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def windows(x,ids,H=None):
    offset=torch.arange(-96,0,device=x.device) if H is None else torch.arange(H,device=x.device)
    return x[ids[:,None]+offset]
def inputs(d,ids,kind):
    keys=['ffill' if kind in EXTERNAL+['DUET_ffill'] else 'repair','eff','gap','slow_mu','slow_scale']
    return tuple(windows(d[k],ids) for k in keys)
def make_model(job,data):
    n=len(data['columns']);kind=job['model']
    return (ExternalModel(kind,n,job['H']) if kind in EXTERNAL else ForecastModel(n,kind,data['embedding'],data['corr'],job['H'],job['seed'])).cuda()

def train(job,data,d,tag):
    token=reserve(tag,'train',job);seed_all(job['seed']);start=time.perf_counter()
    model=make_model(job,data);kind=job['model'];H=job['H'];s4=model.collab is not None
    tr,va,_,bs=STRIDES[job['dataset']]
    ids=torch.arange(96,data['train_end']-H+1,tr,device='cuda');vi=torch.arange(data['train_end'],data['val_end']-H+1,va,device='cuda')
    assert int(ids.max())+H<=data['train_end'] and int(vi.max())+H<=data['val_end']
    warm=None
    if s4:
        s3tag=key(job['dataset'],job['scenario'],H,job['seed'],'S3_Base')
        selected=json.loads((OUT/'registry'/f'{s3tag}.train.json').read_text(encoding='utf-8'));assert selected['status']=='locked'
        path=OUT/'cache'/f'{s3tag}.pt';assert digest(path)==selected['checkpoint_sha256'];warm=digest(path)
        state=torch.load(path,map_location='cpu',weights_only=True)
        model.base.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('base.')});del state
    best=float('inf');best_epoch=-1;best_state=None;records=[]
    def record(epoch,stage,sums,steps):
        nonlocal best,best_epoch,best_state
        model.eval();error=count=0.
        with torch.no_grad():
            for origins in vi.split(bs):
                y=model(*inputs(d,origins,kind))[0];target=windows(d['labels'],origins,H);valid=target.isfinite()
                error+=(y[valid]-target[valid]).abs().sum().item();count+=int(valid.sum())
        val=error/count;assert np.isfinite(val);improved=val<best
        if improved:
            best=val;best_epoch=epoch;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        row=dict(key=tag,epoch=epoch,stage=stage,val_mae=val,best_epoch=best_epoch,train_task=sums[0]/max(steps,1),rec=sums[1]/max(steps,1),align=sums[2]/max(steps,1),structure=sums[3]/max(steps,1),seconds=time.perf_counter()-start)
        records.append(row)
        with (OUT/'epochs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print(f'TRAIN {tag} epoch={epoch} val={val:.6f} best={best_epoch} seconds={row["seconds"]:.1f}',flush=True)
        return improved
    if s4:record(0,'initial',np.zeros(4),0)
    opt=None if s4 else torch.optim.Adam(model.parameters(),lr=.001);bad=0
    for epoch in range(1,13 if s4 else 16):
        stage='reconstruction' if s4 and epoch<=4 else 'joint' if s4 else 'base'
        if s4 and epoch in (1,5):
            for p in model.base.parameters():p.requires_grad_(epoch==5)
            opt=torch.optim.Adam(model.collab.parameters(),lr=.002) if epoch==1 else torch.optim.Adam([{'params':model.collab.parameters(),'lr':.0008},{'params':model.base.parameters(),'lr':.00015}])
            bad=0
        model.train()
        if stage=='reconstruction':model.base.eval()
        sums=np.zeros(4);steps=0
        for batch in torch.randperm(len(ids),device='cuda').split(bs):
            origins=ids[batch];args=inputs(d,origins,kind)
            if s4:
                ix=origins-97;available=ix>=0;ix=ix.clamp_min(0);bounds=[]
                for k,default in [('repair',0.),('gap',0.),('slow_mu',0.),('slow_scale',1.)]:
                    bound=d[k][ix,None].clone();bound[~available]=default;bounds.append(bound)
                args=augment(*args,*bounds,.25 if job['scenario']=='C1' else .5)
            opt.zero_grad(set_to_none=True);zero=args[0].sum()*0;task=rec=align=struct=obs_rec=penalty=zero
            if stage=='reconstruction':collab=model.collab(*args)[1]
            else:
                y,feat,pre,penalty,collab,_=model(*args);target=windows(d['labels'],origins,H);valid=target.isfinite()
                task=F.l1_loss(y[valid],target[valid])
                if kind=='S3_Base' or s4:
                    model.base.eval()
                    with torch.no_grad():_,tf,tp,_=model.base(windows(d['teacher'],origins))
                    model.base.train();align=F.smooth_l1_loss(feat,tf)+F.smooth_l1_loss(pre,tp)
            if s4:
                tx=windows(d['labels'],origins);ok=tx.isfinite();rm=ok & ~args[1];om=ok & args[1]
                rec=F.smooth_l1_loss(collab[rm],tx[rm]) if rm.any() else zero
                obs_rec=F.smooth_l1_loss(collab[om],tx[om]) if om.any() else zero
                struct=model.collab.structure_loss()
            loss=rec+.15*obs_rec+.05*struct if stage=='reconstruction' else task+penalty.mean()+.15*rec+.05*align+.005*struct
            assert torch.isfinite(loss),tag
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            sums+=np.array([task.item(),rec.item(),align.item(),struct.item()]);steps+=1
        improved=record(epoch,stage,sums,steps)
        if stage!='reconstruction':
            bad=0 if improved else bad+1
            if bad>=(3 if s4 else 4):break
    model.load_state_dict(best_state);model.eval().requires_grad_(False)
    path=OUT/'cache'/f'{tag}.pt';torch.save(best_state,path)
    selection=dict(status='locked',key=tag,**job,train_count=1,best_epoch=best_epoch,best_validation_mae=best,epochs=epoch,train_windows=len(ids),val_windows=len(vi),parameters=sum(p.numel() for p in model.parameters()),train_seconds=time.perf_counter()-start,checkpoint_sha256=digest(path),warmstart_s3_sha256=warm)
    write_json(token,selection)
    if s4:
        relation_names=['W_lin','A','gamma','E','P']
        relation={k:p.numel() for k,p in model.collab.named_parameters() if k in relation_names}
        write_json(OUT/'audit'/f'{tag}.relations.json',dict(**job,relation_parameters=relation,total_relation_parameters=sum(relation.values()),collaborator_parameters=sum(p.numel() for p in model.collab.parameters())))
    if kind=='S4_Cluster_Full':
        frame=pd.DataFrame(model.collab.memberships().detach().cpu().numpy(),index=data['columns'],columns=[f'cluster_{i+1}' for i in range(model.collab.k)])
        frame['g_gate']=model.collab.gamma.sigmoid().detach().cpu().numpy();frame.to_csv(OUT/'memberships'/f'{tag}.csv')
    return model

def evaluate_once(model,job,data,d,tag):
    selection=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'));assert selection['status']=='locked'
    assert digest(OUT/'cache'/f'{tag}.pt')==selection['checkpoint_sha256']
    token=reserve(tag,'test',dict(**job,checkpoint_sha256=selection['checkpoint_sha256']))
    H=job['H'];_,_,stride,bs=STRIDES[job['dataset']]
    ids=torch.arange(data['val_end'],len(data['obs'])-H+1,stride,device='cuda');parts=[];calls=0;start=time.perf_counter()
    channel=np.zeros((len(data['columns']),4),np.float64)
    with torch.no_grad():
        for origins in ids.split(bs):
            pred=model.predict_causal(*inputs(d,origins,job['model']))[0].cpu().numpy().astype(np.float64)
            assert np.isfinite(pred).all();oi=origins.cpu().numpy();calls+=len(oi)
            target=data['clean'][oi[:,None]+np.arange(H)].astype(np.float64);valid=np.isfinite(target)
            error=np.where(valid,pred-target,0.);fault=(data['maskgap'][oi-1]>=24)&data['blocked'][oi-1];fv=valid & fault[:,None,:]
            parts.append(np.stack([oi,(error**2).sum((1,2)),np.abs(error).sum((1,2)),valid.sum((1,2)),(error**2*fv).sum((1,2)),fv.sum((1,2))],1))
            channel+=np.stack([(error**2).sum((0,1)),valid.sum((0,1)),(error**2*fv).sum((0,1)),fv.sum((0,1))],1)
    a=np.concatenate(parts);total=a[:,1:].sum(0)
    path=OUT/'scores'/f'{tag}.csv';pd.DataFrame(a,columns=['origin','se','ae','count','fault_se','fault_count']).to_csv(path,index=False)
    ch=pd.DataFrame(channel,index=data['columns'],columns=['se','count','fault_se','fault_count']);ch.to_csv(OUT/'scores'/f'{tag}.channels.csv')
    metrics=dict(**job,key=tag,mse=total[0]/total[2],mae=total[1]/total[2],fault_mse=total[3]/total[4] if total[4] else None,fault_count=int(total[4]),scored_points=int(total[2]),origins=len(ids),test_seconds=time.perf_counter()-start)
    write_json(token,dict(status='complete',train_count=1,test_passes=1,origin_predictions=calls,score_sha256=digest(path),checkpoint_sha256=selection['checkpoint_sha256'],metrics=metrics))
    print('TEST LOCKED',tag,metrics['mse'],metrics['mae'],flush=True)
    return metrics

def integrity():
    before=json.loads((HERE/'protected_before.json').read_text(encoding='utf-8'))
    changed=[p for p,h in before.items() if not (ROOT/p).exists() or digest(ROOT/p)!=h]
    assert not changed,changed
    return dict(unchanged=True,files=len(before))

def main():
    setup();gates=json.loads((HERE/'gate_results.json').read_text(encoding='utf-8'))
    assert gates['all_passed'] and gates['algorithm_specification_compliance'],'Mandatory gates failed; no training is permitted'
    OUT.mkdir(exist_ok=False)
    for s in ['registry','audit','cache','scores','figures','memberships']:(OUT/s).mkdir()
    start=time.perf_counter();tasks=matrix();sources={p.name:digest(p) for p in HERE.glob('*.py')}
    write_json(OUT/'config.json',CONFIG);write_json(OUT/'matrix.json',tasks);write_json(OUT/'audit/source_lock.json',sources)
    write_json(OUT/'environment.json',dict(python=sys.executable,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),pid=os.getpid()))
    write_json(OUT/'audit/protected_initial.json',integrity());rows=[]
    try:
        # Process one damage stream at a time; sort dependencies before all S4 variants.
        units=list(dict.fromkeys((j['dataset'],j['scenario'],j['seed']) for j in tasks.values()))
        for dataset,scenario,seed in units:
            data=load_dataset(dataset,scenario,seed)
            write_json(OUT/'audit'/f'{dataset}_{scenario}_{seed}_data.json',data['metadata'])
            d={k:torch.tensor(data[k],device='cuda') for k in ['obs','ffill','repair','eff','gap','slow_mu','slow_scale']}
            te=data['train_end'];ve=data['val_end'];clean_train=data['clean'][:te]
            # Clean teacher is exclusively training-prefix data; native NaNs preserved in mask.
            teacher=causal_stream(np.nan_to_num(clean_train),np.isfinite(clean_train))[0]
            d['teacher']=torch.tensor(teacher,device='cuda');d['labels']=torch.tensor(data['clean'][:ve],device='cuda')
            jobs=[(tag,j) for tag,j in tasks.items() if (j['dataset'],j['scenario'],j['seed'])==(dataset,scenario,seed)]
            jobs.sort(key=lambda item:(item[1]['H'],item[1]['model'].startswith('S4')))
            for tag,job in jobs:
                assert sources=={p.name:digest(p) for p in HERE.glob('*.py')},'Source changed after protocol lock'
                model=train(job,data,d,tag)
                rows.append(evaluate_once(model,job,data,d,tag));pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
                del model;torch.cuda.empty_cache()
                write_json(OUT/'progress.json',dict(completed=len(rows),total=len(tasks),elapsed_seconds=time.perf_counter()-start,last_key=tag))
            del d,data;torch.cuda.empty_cache()
        write_json(OUT/'audit/protected_final.json',integrity())
        write_json(OUT/'runtime.json',dict(complete=True,unique_combinations=len(rows),elapsed_seconds=time.perf_counter()-start,algorithm_specification_compliance=True))
    except Exception:
        write_json(OUT/'failure.json',dict(traceback=traceback.format_exc(),completed=len(rows),elapsed_seconds=time.perf_counter()-start));raise
    finally:
        from export_report import main as report
        report()

if __name__=='__main__':main()
