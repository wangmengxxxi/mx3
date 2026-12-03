"""One locked 4x3x5 experiment. No test-driven retry or hyperparameter search."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import argparse,hashlib,json,random,time,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from channel_cluster_collab import ROOT,SEED,L,H,MODELS,ForecastModel
from protocol import load_dataset,causal_stream
from test_s4_causality import future_gate,model_gate,batch_isolation_gate
OUT=Path(__file__).parent/'runs_v1'
DATASETS=['ETTh1','ETTh2','AQShunyi','Weather']
SCENARIOS=['C1','O1','O2']
CONFIG=dict(seed=SEED,L=L,H=H,width=512,epochs=15,patience=4,batch_size=64,
    split='7:1:2',stride_hourly=2,stride_weather=4,bootstrap_replicates=2000,
    bootstrap_block_steps=384,threshold_total_gain=.05,threshold_fault_gain=.10,
    threshold_c1_regression=.01,threshold_cluster_physical_margin=.05,
    aggregate='equal-cell mean relative MSE reduction',
    significance='aggregate 95% block-bootstrap lower bound > 0 for S4/S3 and S4/Dense',
    physical='O2 U: predefined within-family overlap minus all-pair overlap > .05 in >=3/4 datasets')
CONFIG['physical_families']={
 'ETTh1':[['HUFL','MUFL','LUFL'],['HULL','MULL','LULL']],
 'ETTh2':[['HUFL','MUFL','LUFL'],['HULL','MULL','LULL']],
 'AQShunyi':[['PM2.5','PM10'],['SO2','NO2','CO','O3'],['TEMP','DEWP']],
 'Weather':[['T (degC)','Tpot (K)','Tlog (degC)'],['VPact (mbar)','sh (g/kg)','H2OC (mmol/mol)'],
            ['SWDR','PAR','max. PAR'],['wv (m/s)','max. wv (m/s)']]}

def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def seed():random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
def snapshot():
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in ['code/DUET','experiments_mvp','experiments_cluster_tta']
        for p in (ROOT/directory).rglob('*') if p.is_file() and '__pycache__' not in str(p) and p.suffix!='.pyc'}
def windows(x,ids,history=True):
    offset=torch.arange(-L,0,device=x.device) if history else torch.arange(H,device=x.device)
    return x[ids[:,None]+offset]
def inputs(d,ids,kind):
    key='obs' if kind=='B0' else 'ffill' if kind=='B1' else 'repair'
    return windows(d[key],ids),windows(d['eff'],ids),windows(d['gap'],ids)
def augment(x,m,gap,boundary,boundary_gap):
    """Only training: 50% samples, 1..N//4 channels, inclusive lengths 32..96."""
    b,l,n=x.shape; hide=torch.zeros_like(m)
    # Draw on CPU to avoid per-element GPU synchronization.
    for i in range(b):
        if np.random.random()>=.5:continue
        eligible=torch.where(m[i].any(0))[0].cpu().numpy()
        if not len(eligible):continue
        channels=np.random.choice(eligible,min(len(eligible),np.random.randint(1,max(1,n//4)+1)),replace=False)
        for j in channels:
            size=np.random.randint(32,97); start=np.random.randint(0,L-size+1)
            hide[i,start:start+size,j]=True
    mm=m & ~hide
    times=torch.arange(l,device=x.device)[None,:,None].expand(b,l,n)
    idx=torch.where(mm,times+1,0).cummax(1).values
    # Boundary is from origin-L-1, never a hidden first sample of this window.
    padded=torch.cat([boundary,x],1)
    filled=padded.gather(1,idx)
    # Refill ALL invalid points of augmented channels: otherwise a value hidden
    # at s could survive indirectly in an originally missing ffilled point s+1.
    affected=hide.any(1,keepdim=True)
    xx=torch.where(affected & ~mm,filled,x)
    gg=torch.where(idx>0,times+1-idx,boundary_gap+times+1).float()
    return xx,mm,gg

def train(d,name,scenario,kind,embedding):
    seed(); device=d['obs'].device; te=d['train_end']; ve=d['val_end']; stride=d['stride']
    ids=torch.arange(L,te-H+1,stride,device=device); vi=torch.arange(te,ve-H+1,stride,device=device)
    assert int(ids.max())+H<=te and int(vi.max())+H<=ve
    model=ForecastModel(d['obs'].shape[1],kind,embedding).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.0005 if name=='ETTh1' else .001)
    best=float('inf'); best_epoch=0; state=None; records=[]; started=time.perf_counter()
    for epoch in range(1,16):
        model.train(); sums=np.zeros(4); steps=0
        for bi in torch.randperm(len(ids),device=device).split(64):
            origins=ids[bi]; x,m,g=inputs(d,origins,kind)
            if model.collab:
                ix=origins-L-1;available=ix>=0;ix=ix.clamp_min(0)
                boundary=d['repair'][ix,None].clone();boundary[~available]=0
                boundary_gap=d['gap'][ix,None].clone();boundary_gap[~available]=0
                x,m,g=augment(x,m,g,boundary,boundary_gap)
            opt.zero_grad(set_to_none=True)
            y,feat,pre,penalty,collab,_=model(x,m,g)
            target=windows(d['labels_train_val'],origins,False); valid=target.isfinite()
            task=F.l1_loss(y[valid],target[valid]); align=task*0; rec=task*0
            if kind not in ('B0','B1'):
                model.base.eval()
                with torch.no_grad():
                    # clean teacher is strictly within training split; causal ffill cached there only.
                    _,tf,tp,_=model.base(windows(d['teacher'],origins))
                model.base.train()
                align=F.smooth_l1_loss(feat,tf)+F.smooth_l1_loss(pre,tp)
            if model.collab:
                target_x=windows(d['labels_train_val'],origins); ok=target_x.isfinite()
                rec=F.smooth_l1_loss(collab[ok],target_x[ok])
            div=model.collab.diversity() if model.collab else task*0
            loss=task+penalty.mean()+.15*rec+.05*align+.02*div
            assert torch.isfinite(loss),f'nonfinite {name} {scenario} {kind}'
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            sums+=np.array([task.item(),rec.item(),align.item(),div.item()]);steps+=1
        model.eval(); error=count=0
        with torch.no_grad():
            for origins in vi.split(64):
                y=model(*inputs(d,origins,kind))[0]
                target=windows(d['labels_train_val'],origins,False); valid=target.isfinite()
                error+=(y[valid]-target[valid]).abs().sum().item();count+=int(valid.sum())
        val=error/count
        if val<best:
            best=val;best_epoch=epoch
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        row=dict(dataset=name,scenario=scenario,model=kind,epoch=epoch,val_mae=val,best_epoch=best_epoch,
            train_mae=sums[0]/steps,reconstruction=sums[1]/steps,alignment=sums[2]/steps,
            diversity=sums[3]/steps,elapsed_seconds=time.perf_counter()-started)
        records.append(row)
        with (OUT/'epochs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print(f'TRAIN {name} {scenario} {kind} epoch={epoch} val={val:.6f} best={best_epoch} elapsed={row["elapsed_seconds"]:.1f}s',flush=True)
        if epoch-best_epoch>=4:break
    model.load_state_dict(state);model.eval()
    torch.save(state,OUT/'cache'/f'{name}_{scenario}_{kind}.pt')
    record=dict(dataset=name,scenario=scenario,model=kind,best_epoch=best_epoch,best_validation_mae=best,
        epochs=len(records),train_windows=len(ids),validation_windows=len(vi),
        parameters=sum(p.numel() for p in model.parameters()),train_seconds=time.perf_counter()-started)
    write_json(OUT/'audit'/f'{name}_{scenario}_{kind}_selection.json',record)
    return model,records,record

class FinalScorer:
    """Only this scorer reads test clean values. Models never receive this object."""
    def __init__(self,clean,blocked,maskgap):self.clean=clean;self.blocked=blocked;self.maskgap=maskgap
    def score(self,pred,origins):
        ix=origins[:,None]+np.arange(H); target=self.clean[ix];valid=np.isfinite(target)
        res=np.where(valid,pred-target,0.)
        # true outage at window tail AND observed tail gap >=24 (not detector-triggered).
        fault=(self.maskgap[origins-1]>=24)&self.blocked[origins-1]
        fv=valid&fault[:,None,:]
        return np.stack([(res*res).sum((1,2)),np.abs(res).sum((1,2)),valid.sum((1,2)),
            (res*res*fv).sum((1,2)),fv.sum((1,2))],1),target

def evaluate_once(models,d,scorer,name,scenario):
    ledger=OUT/'audit'/f'{name}_{scenario}_test_ledger.json'
    if ledger.exists():raise RuntimeError('Refusing repeated test evaluation: '+str(ledger))
    invalidated=int((OUT/'audit'/'invalidated_batch_scores'/ledger.name).exists())
    write_json(ledger,dict(status='started',valid_test_passes=1,invalidated_test_passes=invalidated,models=MODELS))
    ids=torch.arange(d['val_end'],len(d['obs'])-H+1,d['stride'],device=d['obs'].device)
    stats={k:[] for k in MODELS};case_saved=False
    with torch.no_grad():
        for origins in ids.split(64):
            # All predictions exist before the scorer receives labels.
            predictions={k:v.predict_causal(*inputs(d,origins,k)) for k,v in models.items()}
            oi=origins.cpu().numpy()
            for k,p in predictions.items():
                values,target=scorer.score(p[0].cpu().numpy(),oi);stats[k].append(values)
            if scenario=='O2' and not case_saved:
                eligible=(scorer.maskgap[oi-1]>=96)&scorer.blocked[oi-1]
                hit=np.argwhere(eligible)
                if len(hit):
                    # First eligible origin/channel by chronological order, independent of error.
                    bi,j=hit[0];t=int(oi[bi]);case_saved=True
                    # Historical clean accessed exclusively here, inside final scoring/diagnostics.
                    case=dict(dataset=name,scenario=scenario,origin=t,channel=int(j),name=d['columns'][j],
                        clean=scorer.clean[t-L:t+H,j].tolist(),mask=d['mask'][t-L:t,j].cpu().tolist(),
                        s3_input=predictions['S3_Base'][5][bi,:,j].cpu().tolist(),
                        s4_input=predictions['S4_Cluster_Full'][5][bi,:,j].cpu().tolist(),
                        s3_prediction=predictions['S3_Base'][0][bi,:,j].cpu().tolist(),
                        s4_prediction=predictions['S4_Cluster_Full'][0][bi,:,j].cpu().tolist())
                    write_json(OUT/'cases'/f'{name}_O2.json',case)
    rows=[]
    for k,parts in stats.items():
        a=np.concatenate(parts);total=a.sum(0)
        frame=pd.DataFrame(a,columns=['se','ae','count','fault_se','fault_count'])
        frame.insert(0,'origin',ids.cpu().numpy());frame.to_csv(OUT/'scores'/f'{name}_{scenario}_{k}.csv',index=False)
        rows.append(dict(dataset=name,scenario=scenario,model=k,mse=total[0]/total[2],mae=total[1]/total[2],
            fault_mse=total[3]/total[4] if total[4] else None,fault_count=int(total[4]),scored_points=int(total[2]),origins=len(ids)))
    write_json(ledger,dict(status='complete',valid_test_passes=1,invalidated_test_passes=invalidated,models=MODELS,origins=len(ids)))
    return rows

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--resume-causal-audit',action='store_true',help='Reuse locked selections after documented numerical audit correction only')
    args=parser.parse_args()
    for sub in ['audit','cache','scores','figures','cases','memberships']:(OUT/sub).mkdir(parents=True,exist_ok=True)
    resume=args.resume_causal_audit
    if (OUT/'config.json').exists() and not resume:raise RuntimeError('Locked run exists. Do not rerun tests.')
    if resume:
        assert (OUT/'audit'/'protocol_correction.json').exists()
        assert json.loads((OUT/'config.json').read_text(encoding='utf-8'))==CONFIG
    assert (OUT/'audit'/'preflight_causality.json').exists(),'Run mandatory causality gate first'
    if not resume:write_json(OUT/'config.json',CONFIG)
    write_json(OUT/'audit'/('source_hashes_causal_correction.json' if resume else 'source_hashes.json'),{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
        for p in Path(__file__).parent.glob('*.py')})
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    write_json(OUT/'environment.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
    before=snapshot()
    if resume:assert before==json.loads((OUT/'audit'/'protected_before.json').read_text(encoding='utf-8'))
    else:write_json(OUT/'audit'/'protected_before.json',before)
    start=time.perf_counter();rows=[];selections=[];epochs=[]
    for name in DATASETS:
        for scenario in SCENARIOS:
            data=load_dataset(name,scenario);write_json(OUT/'audit'/f'{name}_{scenario}_data.json',data['metadata'])
            te,ve=data['train_end'],data['val_end'];clean_train=data['clean'][:te]
            teacher=causal_stream(np.nan_to_num(clean_train),np.isfinite(clean_train))[0]
            scorer=FinalScorer(data.pop('clean'),data['blocked'],data['maskgap'])
            d={k:torch.tensor(data[k],device='cuda') for k in ['obs','mask','ffill','repair','eff','gap']}
            d.update(train_end=te,val_end=ve,stride=data['stride'],columns=data['columns'],
                labels_train_val=torch.tensor(scorer.clean[:ve],device='cuda'),teacher=torch.tensor(teacher,device='cuda'))
            models={}
            for kind in MODELS:
                cached=OUT/'cache'/f'{name}_{scenario}_{kind}.pt'
                selected=OUT/'audit'/f'{name}_{scenario}_{kind}_selection.json'
                if resume and cached.exists() and selected.exists():
                    selection=json.loads(selected.read_text(encoding='utf-8'))
                    seed();model=ForecastModel(d['obs'].shape[1],kind,data['embedding']).cuda()
                    model.load_state_dict(torch.load(cached,weights_only=True));model.eval()
                    logs=[json.loads(line) for line in (OUT/'epochs.jsonl').read_text(encoding='utf-8').splitlines()]
                    logs=[r for r in logs if r['dataset']==name and r['scenario']==scenario and r['model']==kind]
                    print(f'REUSE LOCKED {name} {scenario} {kind}',flush=True)
                else:model,logs,selection=train(d,name,scenario,kind,data['embedding'])
                models[kind]=model;epochs+=logs;selections.append(selection)
            # Trained audit uses VALIDATION origin only; no repeated scored test inference.
            t=min(ve-H,te+120)
            audit=future_gate(models,data['obs'][:ve],data['mask'][:ve],t,'cuda')
            audit['cross_origin_isolation']=batch_isolation_gate(models,data['obs'][:ve],data['mask'][:ve],t,'cuda')
            write_json(OUT/'audit'/f'{name}_{scenario}_trained_causality.json',audit)
            for k in ['S4_Cluster_Full']:
                u=models[k].collab.memberships().detach().cpu().numpy()
                pd.DataFrame(u,index=data['columns'],columns=[f'cluster_{i+1}' for i in range(u.shape[1])]).to_csv(OUT/'memberships'/f'{name}_{scenario}.csv')
            rows+=evaluate_once(models,d,scorer,name,scenario)
            pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
            pd.DataFrame(selections).to_csv(OUT/'selection.csv',index=False)
            pd.DataFrame(epochs).to_csv(OUT/'epochs.csv',index=False)
            print(f'CELL COMPLETE {name} {scenario} wall={time.perf_counter()-start:.1f}s',flush=True)
            del models,d,scorer,data;torch.cuda.empty_cache()
    after=snapshot();assert before==after,'Protected paths changed'
    write_json(OUT/'audit'/'protected_integrity.json',dict(unchanged=True,files=len(before),before=before,after=after))
    prior=json.loads((OUT/'audit'/'protocol_correction.json').read_text(encoding='utf-8'))['prior_wall_seconds'] if resume else 0
    write_json(OUT/'runtime.json',dict(total_seconds=time.perf_counter()-start+prior,complete=True,cells=12,models=60,
        correction_resumed=resume,invalidated_scored_cells=6 if resume else 0))
    print('EXPERIMENT COMPLETE',flush=True)

if __name__=='__main__':main()
