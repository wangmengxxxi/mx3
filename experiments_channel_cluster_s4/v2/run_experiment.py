"""Fresh-only, uninterrupted v2 experiment. No resume or repeated test option."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys
sys.dont_write_bytecode=True
import hashlib,json,random,time,subprocess
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from channel_cluster_collab import ROOT,SEED,L,H,MODELS,ForecastModel
from protocol import load_dataset,causal_stream
from test_s4_causality_v2 import future_gate,batch_isolation_gate
HERE=Path(__file__).resolve().parent
OUT=HERE.parent/'runs_v2'
DATASETS=['ETTh1','ETTh2','AQShunyi','Weather'];SCENARIOS=['C1','O1','O2']
CONFIG=dict(version=2,seed=SEED,L=L,H=H,width=512,base_lr=.001,base_epochs=15,patience=4,batch_size=64,
    s4_epoch0=True,stage1_epochs=4,stage1_lr=.002,stage2_epochs=9,stage2_collab_lr=.0008,stage2_base_lr_factor=.15,
    W_slow=192,slow_floor=.03,tau_initial=48.,raw_z_limit=3.,top2_temperature=.2,
    augmentation_probability={'C1':.25,'O1':.5,'O2':.5},structure_weight=.05,
    clusters='min(N,ceil(sqrt(N))+1)',split='7:1:2',stride_rule='4 if median sampling interval <1 hour else 2',
    bootstrap_replicates=2000,bootstrap_block_steps=384,threshold_total_gain=.05,threshold_fault_gain=.10,
    threshold_c1_regression=.01,threshold_cluster_physical_margin=.08,
    aggregate='equal-cell mean relative MSE reduction',
    physical='fixed O2, training-clean pairwise |R|>=.50 strong, |R|<.20 weak; mean Mstrong - mean Mweak >.08 in >=3/4',
    cluster_gate='long-outage wins > half AND mean relative gain >0 AND 95% CI lower>0',
    test='predict_causal singleton from first origin; one pass, zero invalidated; no resume',
    scope='one seed, revised method informed by v1; same historical test series is not an unseen confirmation set')

def write_json(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def seed():random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
def snapshot():
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for directory in ['code/DUET','experiments_mvp','experiments_cluster_tta','experiments_channel_cluster_s4/runs_v1']
        for p in (ROOT/directory).rglob('*') if p.is_file()}
def source_hashes():return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}
def windows(x,ids,history=True):
    offset=torch.arange(-L,0,device=x.device) if history else torch.arange(H,device=x.device)
    return x[ids[:,None]+offset]
def inputs(d,ids,kind):
    key='obs' if kind=='B0' else 'ffill' if kind=='B1' else 'repair'
    return tuple(windows(d[k],ids) for k in [key,'eff','gap','slow_mu','slow_scale'])

def augment(x,m,gap,slow_mu,slow_scale,boundary_x,boundary_gap,boundary_mu,boundary_scale,probability=.5):
    b,l,n=x.shape;hide=torch.zeros_like(m)
    eligible_all=m.any(1).cpu().numpy()
    for i in range(b):
        if np.random.random()>=probability:continue
        eligible=np.flatnonzero(eligible_all[i])
        if not len(eligible):continue
        channels=np.random.choice(eligible,min(len(eligible),np.random.randint(1,max(1,n//4)+1)),replace=False)
        for j in channels:
            size=np.random.randint(32,97);start=np.random.randint(0,L-size+1)
            hide[i,start:start+size,j]=True
    mm=m & ~hide
    times=torch.arange(l,device=x.device)[None,:,None].expand(b,l,n)
    idx=torch.where(mm,times+1,0).cummax(1).values
    affected=hide.any(1,keepdim=True);invalid=affected & ~mm
    def freeze(values,boundary):return torch.where(invalid,torch.cat([boundary,values],1).gather(1,idx),values)
    xx=freeze(x,boundary_x);mu=freeze(slow_mu,boundary_mu);scale=freeze(slow_scale,boundary_scale)
    gg=torch.where(idx>0,times+1-idx,boundary_gap+times+1).float()
    return xx,mm,gg,mu,scale

def train(d,name,scenario,kind,embedding,corr,s3_state=None):
    seed();device=d['obs'].device;te=d['train_end'];ve=d['val_end'];stride=d['stride']
    ids=torch.arange(L,te-H+1,stride,device=device);vi=torch.arange(te,ve-H+1,stride,device=device)
    assert int(ids.max())+H<=te and int(vi.max())+H<=ve
    model=ForecastModel(d['obs'].shape[1],kind,embedding,corr).to(device)
    s4=model.collab is not None
    if s4:
        assert s3_state is not None
        model.base.load_state_dict(s3_state)
    best=float('inf');best_epoch=0;state=None;records=[];started=time.perf_counter()
    def validation():
        model.eval();error=count=0
        with torch.no_grad():
            for origins in vi.split(64):
                y=model(*inputs(d,origins,kind))[0]
                target=windows(d['labels_train_val'],origins,False);valid=target.isfinite()
                error+=(y[valid]-target[valid]).abs().sum().item();count+=int(valid.sum())
        return error/count
    def record(epoch,stage,sums,steps):
        nonlocal best,best_epoch,state
        val=validation()
        improved=val<best
        if improved:
            best=val;best_epoch=epoch
            state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        row=dict(dataset=name,scenario=scenario,model=kind,epoch=epoch,stage=stage,val_mae=val,best_epoch=best_epoch,
            train_mae=sums[0]/max(steps,1),reconstruction=sums[1]/max(steps,1),alignment=sums[2]/max(steps,1),
            structure=sums[3]/max(steps,1),elapsed_seconds=time.perf_counter()-started)
        records.append(row)
        with (OUT/'epochs.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print(f'TRAIN {name} {scenario} {kind} epoch={epoch} stage={stage} val={val:.6f} best={best_epoch}',flush=True)
        return improved
    if s4:record(0,'initial',np.zeros(4),0)
    opt=torch.optim.Adam(model.parameters(),lr=CONFIG['base_lr']) if not s4 else None
    bad=0
    for epoch in range(1,14 if s4 else 16):
        stage='reconstruction' if s4 and epoch<=4 else 'joint' if s4 else 'base'
        if s4 and epoch in (1,5):
            for p in model.base.parameters():p.requires_grad_(epoch==5)
            opt=torch.optim.Adam(model.collab.parameters(),lr=.002) if epoch==1 else torch.optim.Adam([
                {'params':model.collab.parameters(),'lr':.0008},{'params':model.base.parameters(),'lr':.15*CONFIG['base_lr']}])
            bad=0
        model.train()
        if stage=='reconstruction':model.base.eval()
        sums=np.zeros(4);steps=0
        for bi in torch.randperm(len(ids),device=device).split(64):
            origins=ids[bi];args=inputs(d,origins,kind)
            if s4:
                ix=origins-L-1;available=ix>=0;ix=ix.clamp_min(0)
                bounds=[]
                for key,default in [('repair',0.),('gap',0.),('slow_mu',0.),('slow_scale',1.)]:
                    boundary=d[key][ix,None].clone();boundary[~available]=default;bounds.append(boundary)
                args=augment(*args,*bounds,CONFIG['augmentation_probability'][scenario])
            opt.zero_grad(set_to_none=True)
            zero=args[0].sum()*0;task=align=rec=struct=zero
            if stage=='reconstruction':collab=model.collab(*args)[1]
            else:
                y,feat,pre,penalty,collab,_=model(*args)
                target=windows(d['labels_train_val'],origins,False);valid=target.isfinite()
                task=F.l1_loss(y[valid],target[valid])
                if kind not in ('B0','B1'):
                    model.base.eval()
                    with torch.no_grad():_,tf,tp,_=model.base(windows(d['teacher'],origins))
                    model.base.train()
                    align=F.smooth_l1_loss(feat,tf)+F.smooth_l1_loss(pre,tp)
            if s4:
                target_x=windows(d['labels_train_val'],origins);ok=target_x.isfinite()
                rec_mask=ok & ~args[1];obs_mask=ok & args[1]
                rec=F.smooth_l1_loss(collab[rec_mask],target_x[rec_mask]) if rec_mask.any() else zero
                obs_rec=F.smooth_l1_loss(collab[obs_mask],target_x[obs_mask]) if obs_mask.any() else zero
                struct=model.collab.structure_loss()
            loss=rec+.15*obs_rec+.05*struct if stage=='reconstruction' else task+penalty.mean()+.15*rec+.05*align+.05*struct
            assert torch.isfinite(loss),f'nonfinite {name} {scenario} {kind}'
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step()
            sums+=np.array([task.item(),rec.item(),align.item(),struct.item()]);steps+=1
        improved=record(epoch,stage,sums,steps)
        if stage!='reconstruction':
            bad=0 if improved else bad+1
            if bad>=4:break
    model.load_state_dict(state);model.eval()
    for p in model.parameters():p.requires_grad_(False)
    torch.save(state,OUT/'cache'/f'{name}_{scenario}_{kind}.pt')
    selection=dict(dataset=name,scenario=scenario,model=kind,best_epoch=best_epoch,best_validation_mae=best,
        epochs=max(r['epoch'] for r in records),train_windows=len(ids),validation_windows=len(vi),
        parameters=sum(p.numel() for p in model.parameters()),train_seconds=time.perf_counter()-started,
        warmstart_s3_sha256=hashlib.sha256((OUT/'cache'/f'{name}_{scenario}_S3_Base.pt').read_bytes()).hexdigest() if s4 else None,
        selected_sha256=hashlib.sha256((OUT/'cache'/f'{name}_{scenario}_{kind}.pt').read_bytes()).hexdigest())
    write_json(OUT/'audit'/f'{name}_{scenario}_{kind}_selection.json',selection)
    return model,records,selection

class FinalScorer:
    """Test labels only used here, after all model selections are locked."""
    def __init__(self,clean,blocked,maskgap):self.clean=clean;self.blocked=blocked;self.maskgap=maskgap
    def score(self,pred,origins):
        target=self.clean[origins[:,None]+np.arange(H)];valid=np.isfinite(target)
        res=np.where(valid,pred-target,0.)
        fault=(self.maskgap[origins-1]>=24)&self.blocked[origins-1];fv=valid&fault[:,None,:]
        return np.stack([(res*res).sum((1,2)),np.abs(res).sum((1,2)),valid.sum((1,2)),
            (res*res*fv).sum((1,2)),fv.sum((1,2))],1)

def evaluate_once(models,d,scorer,name,scenario):
    ledger=OUT/'audit'/f'{name}_{scenario}_test_ledger.json'
    # Exclusive creation is a permanent one-shot token, including failed passes.
    with ledger.open('x',encoding='utf-8') as f:json.dump(dict(status='started',valid_test_passes=0,invalidated_test_passes=0),f)
    ids=torch.arange(d['val_end'],len(d['obs'])-H+1,d['stride'],device=d['obs'].device)
    stats={k:[] for k in MODELS};calls={k:0 for k in MODELS}
    channel_totals={k:np.zeros((len(d['columns']),6),dtype=np.float64) for k in MODELS}
    fixed_case=json.loads((HERE.parent/'runs_v1'/'cases'/f'{name}_O2.json').read_text(encoding='utf-8')) if scenario=='O2' else None
    if fixed_case is not None:
        origin_array=ids.cpu().numpy()
        first=np.argwhere((scorer.maskgap[origin_array-1]>=96)&scorer.blocked[origin_array-1])[0]
        assert (int(origin_array[first[0]]),int(first[1]))==(fixed_case['origin'],fixed_case['channel'])
    case_saved=False
    with torch.no_grad():
        for origins in ids.split(64):
            predictions={k:v.predict_causal(*inputs(d,origins,k)) for k,v in models.items()}
            oi=origins.cpu().numpy()
            for k,p in predictions.items():
                pred=p[0].cpu().numpy();stats[k].append(scorer.score(pred,oi));calls[k]+=len(oi)
                target=scorer.clean[oi[:,None]+np.arange(H)];valid=np.isfinite(target)
                err=np.where(valid,(pred-target)**2,0.)
                fault=(scorer.maskgap[oi-1]>=24)&scorer.blocked[oi-1]
                fv=valid&fault[:,None,:];hv=valid&~fault[:,None,:]
                channel_totals[k]+=np.stack([err.sum((0,1)),valid.sum((0,1)),(err*fv).sum((0,1)),
                    fv.sum((0,1)),(err*hv).sum((0,1)),hv.sum((0,1))],1)
            if fixed_case is not None and fixed_case['origin'] in oi:
                bi=int(np.flatnonzero(oi==fixed_case['origin'])[0]);j=fixed_case['channel'];t=fixed_case['origin']
                assert d['columns'][j]==fixed_case['name']
                assert not case_saved
                case=dict(dataset=name,scenario=scenario,origin=t,channel=j,name=d['columns'][j],
                    clean=scorer.clean[t-L:t+H,j].tolist(),mask=d['mask'][t-L:t,j].cpu().tolist(),
                    s3_input=predictions['S3_Base'][5][bi,:,j].cpu().tolist(),s4_input=predictions['S4_Cluster_Full'][5][bi,:,j].cpu().tolist(),
                    dense_input=predictions['S4_Dense_NoCluster'][5][bi,:,j].cpu().tolist(),
                    s3_prediction=predictions['S3_Base'][0][bi,:,j].cpu().tolist(),s4_prediction=predictions['S4_Cluster_Full'][0][bi,:,j].cpu().tolist(),
                    dense_prediction=predictions['S4_Dense_NoCluster'][0][bi,:,j].cpu().tolist(),
                    v1_s4_input=fixed_case['s4_input'],v1_s4_prediction=fixed_case['s4_prediction'])
                write_json(OUT/'cases'/f'{name}_O2.json',case);case_saved=True
    assert fixed_case is None or case_saved
    rows=[]
    for k,parts in stats.items():
        a=np.concatenate(parts);total=a.sum(0)
        frame=pd.DataFrame(a,columns=['se','ae','count','fault_se','fault_count']);frame.insert(0,'origin',ids.cpu().numpy())
        frame.to_csv(OUT/'scores'/f'{name}_{scenario}_{k}.csv',index=False)
        rows.append(dict(dataset=name,scenario=scenario,model=k,mse=total[0]/total[2],mae=total[1]/total[2],
            fault_mse=total[3]/total[4] if total[4] else None,fault_count=int(total[4]),scored_points=int(total[2]),origins=len(ids)))
    channels=[]
    for k,total in channel_totals.items():
        for j,column in enumerate(d['columns']):
            a=total[j]
            channels.append(dict(dataset=name,scenario=scenario,model=k,channel=column,mse=a[0]/a[1] if a[1] else None,
                fault_mse=a[2]/a[3] if a[3] else None,fault_count=int(a[3]),healthy_mse=a[4]/a[5] if a[5] else None,healthy_count=int(a[5])))
    pd.DataFrame(channels).to_csv(OUT/'scores'/f'{name}_{scenario}_channel_metrics.csv',index=False)
    write_json(ledger,dict(status='complete',valid_test_passes=1,invalidated_test_passes=0,literal_single_test_pass=True,
        models=MODELS,origins=len(ids),singleton_forward_calls=calls,inference='predict_causal only',process_id=os.getpid()))
    return rows

def main():
    # Refuse even an empty pre-existing output directory. No delete/resume option.
    OUT.mkdir(exist_ok=False)
    for sub in ['audit','cache','scores','figures','cases','memberships']:(OUT/sub).mkdir()
    start=time.perf_counter();before=snapshot();locked_sources=source_hashes()
    write_json(OUT/'audit'/'protected_before.json',before);write_json(OUT/'audit'/'source_hashes.json',locked_sources)
    write_json(OUT/'config.json',CONFIG)
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    write_json(OUT/'environment.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(0),python=sys.executable,
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),process_id=os.getpid()))
    from test_s4_causality_v2 import main as preflight
    write_json(OUT/'audit'/'preflight_causality.json',preflight())
    rows=[];selections=[];epochs=[]
    for name in DATASETS:
        for scenario in SCENARIOS:
            assert locked_sources==source_hashes(),'Source changed after lock'
            data=load_dataset(name,scenario);write_json(OUT/'audit'/f'{name}_{scenario}_data.json',data['metadata'])
            te,ve=data['train_end'],data['val_end'];clean_train=data['clean'][:te]
            teacher=causal_stream(np.nan_to_num(clean_train),np.isfinite(clean_train))[0]
            scorer=FinalScorer(data.pop('clean'),data['blocked'],data['maskgap'])
            d={k:torch.tensor(data[k],device='cuda') for k in ['obs','mask','ffill','repair','eff','gap','slow_mu','slow_scale']}
            d.update(train_end=te,val_end=ve,stride=data['stride'],columns=data['columns'],
                labels_train_val=torch.tensor(scorer.clean[:ve],device='cuda'),teacher=torch.tensor(teacher,device='cuda'))
            models={}
            for kind in MODELS:
                s3_state=models['S3_Base'].base.state_dict() if kind.startswith('S4') else None
                model,logs,selection=train(d,name,scenario,kind,data['embedding'],data['metadata']['correlation'],s3_state)
                models[kind]=model;epochs+=logs;selections.append(selection)
            t=min(ve-H,te+120)
            audit=future_gate(models,data['obs'][:ve],data['mask'][:ve],t,'cuda')
            audit['cross_origin_isolation']=batch_isolation_gate(models,data['obs'][:ve],data['mask'][:ve],t,'cuda')
            write_json(OUT/'audit'/f'{name}_{scenario}_trained_causality.json',audit)
            u=models['S4_Cluster_Full'].collab.memberships().cpu().numpy()
            frame=pd.DataFrame(u,index=data['columns'],columns=[f'cluster_{i+1}' for i in range(u.shape[1])])
            frame['g_gate']=models['S4_Cluster_Full'].collab.gamma.sigmoid().cpu().numpy()
            frame.to_csv(OUT/'memberships'/f'{name}_{scenario}.csv')
            rows+=evaluate_once(models,d,scorer,name,scenario)
            pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False);pd.DataFrame(selections).to_csv(OUT/'selection.csv',index=False)
            pd.DataFrame(epochs).to_csv(OUT/'epochs.csv',index=False)
            print(f'CELL COMPLETE {name} {scenario} wall={time.perf_counter()-start:.1f}s',flush=True)
            del models,model,d,scorer,data,s3_state;torch.cuda.empty_cache()
    after=snapshot();assert before==after,'Protected paths changed'
    assert locked_sources==source_hashes()
    write_json(OUT/'audit'/'protected_integrity.json',dict(unchanged=True,files=len(before),before=before,after=after))
    write_json(OUT/'runtime.json',dict(total_seconds=time.perf_counter()-start,complete=True,cells=12,models=60,
        uninterrupted=True,process_id=os.getpid(),invalidated_scored_cells=0,literal_single_test_pass=True))
    from export_report import main as export
    export()
    from audit_outputs import main as audit_final
    audit_final()
    print('EXPERIMENT COMPLETE; report and final audit saved',flush=True)

if __name__=='__main__':main()
