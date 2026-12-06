import os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLCONFIGDIR']=str(__import__('pathlib').Path(__file__).resolve().parent/'runs/mpl_cache')
sys.dont_write_bytecode=True
import json,time,random,traceback,argparse,subprocess,hashlib
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from registry import HERE,ROOT,OUT,BASE,CANDIDATE,HARD,CAPACITY,write_json,digest,key,reserve,matrix,source_manifest,integrity,primary_family
from models import ForecastModel,TWO_STAGE,parameter_counts
from data import load_dataset,cross_ridge,STRIDES
from protocol import causal_stream
from augmentation import augment

CONFIG=dict(L=96,H=96,seeds=[2021,2022,2023],width=512,epochs=15,patience=4,lr=.001,clip=5.,
    stage1_epochs=4,stage1_lr=.002,stage2_epochs=8,stage2_collab_lr=.0008,stage2_base_lr=.00015,stage2_patience=3,
    stage1_loss='rec+.15*obs_rec+.05*struct',stage2_loss='task+penalty+.15*rec+.005*struct',
    selection='minimum validation MAE across all stages; earliest tie',warmstart='this-run M1_Ch3_Clip backbone only',
    loss='finite-label L1 prediction; smooth_l1 reconstruction',strides=STRIDES,
    augmentation=dict(C1=.25,O1=.5,O2=.5,RealBlock=.5,block=[32,96],rng='seed+epoch*100000+batch_index'),
    B2='document exact grouped 3-layer convolution; 545*N parameters; observed identity; no slow statistics',
    M2='one tau per channel, initial effective tau=48; 192 valid historical points',
    diagnostic='17 matched units, M2 and M4 Full fixed epoch4; 34 checkpoints; same test session; no selection',
    bootstrap=dict(replicates=10000,block_steps=384,method='circular paired moving blocks; same time indices across models AND seeds within dataset/scenario',
        p='two-sided sign-tail plus-one',primary_holm_hypotheses=15,equal_cell_weight=True),
    primary_family=primary_family(),
    decisions=dict(K1_mse_gain=.03,K1_C1_M2_tolerance=.005,K2_fault_gain=.12,B2_practical_tie=.01,K3_fault_gain=.05,
        K5_relation_saving=.35,K5_mse_tolerance=.01,K5_active='strictly higher mean active cluster count across four structure cells',
        K5_fault='mean relative fault gain vs Hard >=0 across four cells',K6_tolerance=.01,
        K6_reference='C1 mse vs M2; other 13 cells healthy vs M1; M4 vs M2 additional diagnostic',
        K7='fault and reconstruction strict M4<M2<M1; M4 vs Ridge on both endpoints significant'),
    timing='no hard limit, preserve full budget and all origins; foreign GPU load logged',expected_unique=106)

CONFIG.update(expected_unique=25,models=[CANDIDATE,HARD,CAPACITY],warmstart='read-only option1 pure M1 backbone, same unit',
    diagnostic='17 subspace-soft fixed epoch4 checkpoints; hard and capacity main only',
    comparison='fixed intercept plus one learned coordinate within each cluster; shared initial states unchanged',
    subspace=dict(dimension=2,loading='b=2*tanh(q)',initialization='local CPU Generator(seed+37129); q~N(0,.25^2)',
        ridge=.1,denominator_epsilon=1e-5,negative_variance='clamp zero',insufficient_peers='original pooling if fewer than two',
        confidence='original unweighted support, unchanged',prototype='original farthest-first; no spectral init; no graph weighting'),
    capacity=dict(loading='identical NxK coordinates and initialization',aggregation='exp(b_i*b_j) weighted peer mean times original support scaling'),
    primary_comparison=[dict(id='new_vs_old_mse',metric='mse',cells=17),dict(id='new_vs_old_fault',metric='fault_mse',cells=14)],
    structural_family=['subspace_hard_fault','subspace_soft_fault','overlap_with_subspace_fault','interaction_fault','capacity_mse','capacity_fault_mse'],
    interaction='((S-SS)-(H-SH))/H; mean four cells',
    recommendation=dict(improvement=.01,tolerated_degradation=.01,retain_positive_M2_fault=['O1','O2','RealBlock'],automatic_switch=False),
    document_policy='new probe reports only; no automatic new exploration; all historical results immutable')
CONFIG['bootstrap']['primary_holm_hypotheses']=2
CONFIG['bootstrap']['indices']='read-only original indices; separate 2,6,15 hypothesis families'


def setup():
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def seed_all(seed=2021):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def state_digest(state):
    h=hashlib.sha256()
    for k,v in sorted(state.items()):h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def windows(x,ids,H=None):
    offsets=torch.arange(-96,0,device=x.device) if H is None else torch.arange(H,device=x.device)
    return x[ids[:,None]+offsets]
def input_keys(kind):
    first='obs' if kind=='ChannelTokenFormer' else 'ridge' if kind=='B3_CrossRidge_DUET' else 'ffill' if kind=='M0_DUET_ffill' else 'repair'
    return [first,'eff','gap','slow_mu','slow_scale']
def inputs(d,ids,kind):return tuple(windows(d[k],ids) for k in input_keys(kind))
def gpu_data(data):
    keys=['obs','ffill','repair','eff','gap','slow_mu','slow_scale']
    d={k:torch.as_tensor(data[k],device='cuda') for k in keys}
    te=data['train_end'];ve=data['val_end']
    d['labels']=torch.as_tensor(data['clean'][:ve],device='cuda')
    return d
def make_model(job,data):
    corr=np.asarray(data['corr']);assert np.isfinite(corr).all() and (corr>=0).all() and np.allclose(corr,corr.T)
    rng_before=torch.get_rng_state().clone()
    model=ForecastModel(len(data['columns']),job['model'],data['embedding'],data['corr'],job['seed'])
    rng_after=torch.get_rng_state().clone()
    original_kind='M4_Cluster_Hard' if job['model']==HARD else 'M4_Cluster_Full'
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(rng_before)
        original=ForecastModel(len(data['columns']),original_kind,data['embedding'],data['corr'],job['seed'])
        assert torch.equal(torch.get_rng_state(),rng_after)
    for name,v in original.state_dict().items():assert torch.equal(v,model.state_dict()[name]),name
    assert sum(p.numel() for p in original.parameters())+model.collab.loading_q.numel()==sum(p.numel() for p in model.parameters())
    model.initialization_audit=dict(loading_q=model.collab.loading_q.detach().tolist(),
        loading_b=(2*model.collab.loading_q.tanh()).detach().tolist(),
        initial_memberships=model.collab.memberships().detach().tolist(),
        prototypes=model.collab.P.detach().tolist(),coordinate_seed=job['seed']+37129,
        all_trainable_state_equal=True,rng_unchanged=True)
    return model.cuda()

def augmented(args,d,origins,epoch,batch_index,job):
    ix=origins-97;available=ix>=0;ix=ix.clamp_min(0);bounds=[]
    for k,default in [('repair',0.),('gap',0.),('slow_mu',0.),('slow_scale',1.)]:
        a=d[k][ix,None].clone();a[~available]=default;bounds.append(a)
    state=np.random.get_state();np.random.seed(job['seed']+epoch*100000+batch_index)
    try:return augment(*args,*bounds,.25 if job['scenario']=='C1' else .5)
    finally:np.random.set_state(state)
def train(job,data,d,smoke=False):
    tag=job['key'];token=None if smoke else reserve(tag,'train',job)
    seed_all(job['seed']);start=time.perf_counter();kind=job['model'];s4=kind in (CANDIDATE,HARD,CAPACITY)
    if kind=='B3_CrossRidge_DUET':
        imputed,fit=cross_ridge(data);d['ridge']=torch.as_tensor(imputed,device='cuda')
        write_json(OUT/'audit'/f'{tag}.ridge.json',fit)
    model=make_model(job,data);counts=parameter_counts(model)
    tr,va,_,bs=STRIDES[job['dataset']]
    ids=torch.arange(96,data['train_end']-96+1,tr,device='cuda');vi=torch.arange(data['train_end'],data['val_end']-96+1,va,device='cuda')
    warm=None
    if s4:
        s3tag=key(job['dataset'],job['scenario'],job['seed'],'M1_Ch3_Clip');p=BASE/'runs/cache'/f'{s3tag}.pt'
        prior=json.loads((BASE/'runs/registry'/f'{s3tag}.train.json').read_text(encoding='utf-8'))
        assert prior['status']=='locked' and digest(p)==prior['checkpoint_sha256']
        state=torch.load(p,map_location='cpu',weights_only=True);model.base.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('base.')});warm=digest(p)
    initial_base=state_digest(model.base.state_dict()) if s4 else None
    init_path=HERE/'smoke/initialization.json' if smoke else OUT/'initialization'/f'{tag}.json'
    write_json(init_path,dict(**job,**model.initialization_audit,initial_base_sha256=initial_base))
    if s4 and hasattr(model.collab,'gamma'):
        write_json(OUT/'audit'/f'{tag}.initial_gate.json',dict(columns=data['columns'],gate=model.collab.gamma.sigmoid().detach().cpu().tolist()))
    diagnostic_state=None;stage1_base=None
    best=float('inf');best_epoch=-1;best_stage=None;best_state=None;bad=0
    torch.cuda.reset_peak_memory_stats()
    def record(epoch,stage,sums,steps):
        nonlocal best,best_epoch,best_stage,best_state
        model.eval();error=count=0.
        with torch.no_grad():
            for origins in vi.split(bs):
                pred=model(*inputs(d,origins,kind))[0];target=windows(d['labels'],origins,96);valid=target.isfinite()
                error+=(pred[valid]-target[valid]).abs().sum().item();count+=int(valid.sum())
        val=error/count;assert np.isfinite(val)
        improved=val<best
        if improved:
            best=val;best_epoch=epoch;best_stage=stage;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        row=dict(key=tag,epoch=epoch,stage=stage,val_mae=val,best_epoch=best_epoch,seconds=time.perf_counter()-start,
                 task=float(sums[0]/max(steps,1)),rec=float(sums[1]/max(steps,1)),structure=float(sums[2]/max(steps,1)))
        path=HERE/'smoke/epochs.jsonl' if smoke else OUT/'epochs.jsonl'
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print('EPOCH',json.dumps(row),flush=True)
        return improved
    if s4:record(0,'Epoch0',np.zeros(3),0)
    opt=None if s4 else torch.optim.Adam(model.parameters(),lr=.001)
    for epoch in range(1,2 if smoke else 13 if s4 else 16):
        stage='Stage1' if s4 and epoch<=4 else 'Stage2' if s4 else 'Base'
        if s4 and epoch in (1,5):
            for p in model.base.parameters():p.requires_grad_(epoch==5)
            opt=torch.optim.Adam([p for p in model.collab.parameters() if p.requires_grad],lr=.002) if epoch==1 else torch.optim.Adam([
                {'params':[p for p in model.collab.parameters() if p.requires_grad],'lr':.0008},{'params':model.base.parameters(),'lr':.00015}])
            bad=0
        model.train()
        if stage=='Stage1':model.base.eval()
        sums=np.zeros(3);steps=0
        # Dedicated order generator prevents architecture-dependent RNG changing training windows.
        gen=torch.Generator(device='cuda').manual_seed(job['seed']+epoch)
        for bi,batch in enumerate(torch.randperm(len(ids),device='cuda',generator=gen).split(bs)):
            origins=ids[batch];args=inputs(d,origins,kind)
            if s4:args=augmented(args,d,origins,epoch,bi,job)
            opt.zero_grad(set_to_none=True);zero=args[0].sum()*0;task=rec=struct=obs_rec=penalty=zero
            if stage=='Stage1':collab=model.collab(*args)[1]
            else:
                pred,feat,pre,penalty,collab,_=model(*args);target=windows(d['labels'],origins,96);valid=target.isfinite()
                task=F.l1_loss(pred[valid],target[valid])
            if s4:
                target=windows(d['labels'],origins);ok=target.isfinite();rm=ok&~args[1];om=ok&args[1]
                rec=F.smooth_l1_loss(collab[rm],target[rm]) if rm.any() else zero
                obs_rec=F.smooth_l1_loss(collab[om],target[om]) if om.any() else zero
                struct=model.collab.structure_loss()
            loss=rec+.15*obs_rec+.05*struct if stage=='Stage1' else task+penalty.mean()+.15*rec+.005*struct
            assert torch.isfinite(loss),tag
            if loss.requires_grad:
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            sums+=np.array([task.item(),rec.item(),struct.item()]);steps+=1
            if kind=='ChannelTokenFormer' and bi%50==0:print('HEARTBEAT',tag,epoch,bi,flush=True)
        if s4 and epoch==4:
            stage1_base=state_digest(model.base.state_dict());assert stage1_base==initial_base
            if job['diagnostic']:diagnostic_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        improved=record(epoch,stage,sums,steps)
        if stage!='Stage1':
            bad=0 if improved else bad+1
            if bad>=(3 if s4 else 4):break
    model.load_state_dict(best_state);model.eval().requires_grad_(False);torch.cuda.synchronize()
    selection=dict(status='locked',**job,train_count=1,best_epoch=best_epoch,selected_stage=best_stage,best_validation_mae=best,epochs=epoch,
        train_seconds=time.perf_counter()-start,peak_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
        peak_reserved_mb=torch.cuda.max_memory_reserved()/1024**2,train_windows=len(ids),val_windows=len(vi),warmstart_m1_sha256=warm,initialization_sha256=digest(init_path),**counts)
    if smoke:
        write_json(HERE/'smoke/result.json',selection);return model,selection
    path=OUT/'cache'/f'{tag}.pt';torch.save(best_state,path);selection['checkpoint_sha256']=digest(path)
    selection.update(initial_base_sha256=initial_base,stage1_base_sha256=stage1_base,diagnostic_state_sha256=None,main_state_sha256=state_digest(best_state))
    if job['diagnostic']:
        assert diagnostic_state is not None
        dp=OUT/'cache'/f'{tag}.epoch4.pt';torch.save(diagnostic_state,dp)
        selection.update(diagnostic_checkpoint_sha256=digest(dp),diagnostic_state_sha256=state_digest(diagnostic_state))
    write_json(token,selection)
    if kind in (CANDIDATE,HARD,CAPACITY):
        df=pd.DataFrame(model.collab.memberships().detach().cpu().numpy(),index=data['columns'],columns=[f'cluster_{i+1}' for i in range(model.collab.k)])
        df['g_gate']=model.collab.gamma.sigmoid().detach().cpu().numpy();df.to_csv(OUT/'memberships'/f'{tag}.csv')
    return model,selection

def evaluate_once(model,job,data,d):
    tag=job['key'];selection=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'))
    assert selection['status']=='locked' and digest(OUT/'cache'/f'{tag}.pt')==selection['checkpoint_sha256']
    same=job['diagnostic'] and selection['main_state_sha256']==selection['diagnostic_state_sha256']
    diag_model=None
    if job['diagnostic']:
        dp=OUT/'cache'/f'{tag}.epoch4.pt';assert digest(dp)==selection['diagnostic_checkpoint_sha256']
        if not same:
            diag_model=make_model(job,data)
            diag_model.load_state_dict(torch.load(dp,map_location='cpu',weights_only=True));diag_model.eval().requires_grad_(False)
    token=reserve(tag,'test',dict(**job,checkpoint_sha256=selection['checkpoint_sha256'],diagnostic_checkpoint_sha256=selection.get('diagnostic_checkpoint_sha256'),diagnostic_reuses_main=same))
    ids=np.arange(data['val_end'],len(data['obs'])-96+1,STRIDES[job['dataset']][2]);start=time.perf_counter()
    parts={'main':[],'epoch4':[]};channels={k:np.zeros((len(data['columns']),8)) for k in parts};seconds={k:0. for k in parts}
    real=job['scenario']=='RealBlock'
    def consume(out,batch,label):
        pred=out[0].cpu().numpy().astype(np.float64);assert np.isfinite(pred).all()
        target=data['clean'][batch[:,None]+np.arange(96)].astype(np.float64);valid=np.isfinite(target)
        error=np.where(valid,pred-target,0.);sq=error**2
        fault=data['blocked'][batch-1] & (data['maskgap'][batch-1]>=24)
        eligible=fault & valid.all(1) if real else fault
        fv=valid & eligible[:,None,:];hv=valid & ~fault[:,None,:]
        recse=np.zeros(len(batch));reccount=np.zeros(len(batch))
        if real:
            hist=batch[:,None]+np.arange(-96,0);truth=data['clean'][hist].astype(np.float64)
            rv=data['blocked'][hist]&np.isfinite(truth);restored=out[5].cpu().numpy().astype(np.float64)
            assert np.isfinite(restored).all()
            re=np.where(rv,restored-truth,0.)**2;recse=re.sum((1,2));reccount=rv.sum((1,2))
        parts[label].append(np.stack([batch,sq.sum((1,2)),np.abs(error).sum((1,2)),valid.sum((1,2)),(sq*fv).sum((1,2)),fv.sum((1,2)),(sq*hv).sum((1,2)),hv.sum((1,2)),recse,reccount],1))
        channels[label]+=np.stack([sq.sum((0,1)),np.abs(error).sum((0,1)),valid.sum((0,1)),(sq*fv).sum((0,1)),fv.sum((0,1)),(sq*hv).sum((0,1)),hv.sum((0,1)),eligible.sum(0)],1)
    with torch.no_grad():
        for batch in np.array_split(ids,max(1,int(np.ceil(len(ids)/32)))):
            origins=torch.as_tensor(batch,device='cuda');args=inputs(d,origins,job['model'])
            torch.cuda.synchronize();tick=time.perf_counter();out=model.predict_causal(*args);torch.cuda.synchronize();seconds['main']+=time.perf_counter()-tick
            consume(out,batch,'main')
            if diag_model is not None:
                tick=time.perf_counter();diag=diag_model.predict_causal(*args);torch.cuda.synchronize();seconds['epoch4']+=time.perf_counter()-tick;consume(diag,batch,'epoch4')
    if same:parts['epoch4']=parts['main'];channels['epoch4']=channels['main'];seconds['epoch4']=0.
    def save(label):
        a=np.concatenate(parts[label]);total=a[:,1:].sum(0);directory=OUT/('scores' if label=='main' else 'diagnostics')
        path=directory/f'{tag}.csv';cp=directory/f'{tag}.channels.csv'
        pd.DataFrame(a,columns=['origin','se','ae','count','fault_se','fault_count','healthy_se','healthy_count','rec_se','rec_count']).to_csv(path,index=False)
        pd.DataFrame(channels[label],index=data['columns'],columns=['se','ae','count','fault_se','fault_count','healthy_se','healthy_count','fault_origins']).to_csv(cp)
        metrics=dict(**job,mse=total[0]/total[2],mae=total[1]/total[2],fault_mse=total[3]/total[4] if total[4] else None,
            healthy_mse=total[5]/total[6] if total[6] else None,reconstruction_mse=total[7]/total[8] if total[8] else None,
            fault_count=int(total[4]),healthy_count=int(total[6]),scored_points=int(total[2]),reconstruction_count=int(total[8]),origins=len(ids),
            inference_seconds=seconds[label],inference_ms_per_origin=seconds[label]*1000/len(ids),test_seconds=time.perf_counter()-start)
        return dict(metrics=metrics,score_sha256=digest(path),channel_score_sha256=digest(cp))
    main=save('main');diagnostic=save('epoch4') if job['diagnostic'] else None
    write_json(token,dict(status='complete',train_count=1,test_passes=1,origin_predictions=len(ids),diagnostic_origin_predictions=len(ids) if diag_model is not None else 0,
        checkpoint_sha256=selection['checkpoint_sha256'],diagnostic_checkpoint_sha256=selection.get('diagnostic_checkpoint_sha256'),diagnostic_reuses_main=same,
        diagnostic_result=diagnostic,**main))
    print('TEST_LOCKED',tag,main['metrics']['mse'],main['metrics']['fault_mse'],flush=True)

def cached_data(job):
    name=f"{job['dataset']}__{job['scenario']}__seed{job['seed']}"
    p=BASE/'data_cache'/f'{name}.pt';meta=p.with_suffix('.json')
    saved=json.loads(meta.read_text(encoding='utf-8'));assert digest(p)==saved['cache_sha256']
    return torch.load(p,map_location='cpu',weights_only=False)

def worker(tag):
    setup();job=matrix()[tag]
    locked=json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'));assert source_manifest()==locked
    frozen=json.loads((OUT/'audit/protocol_lock.json').read_text(encoding='utf-8'))
    for name,sha in frozen.items():assert digest(OUT/name)==sha
    try:
        data=cached_data(job);print('DATA_READY',tag,flush=True);d=gpu_data(data)
        model,_=train(job,data,d);evaluate_once(model,job,data,d)
    except Exception as e:
        write_json(OUT/'audit'/f'{tag}.failure.json',dict(status='failed',error=traceback.format_exc(),**job))
        raise
def main():
    setup();args=argparse.ArgumentParser();args.add_argument('--worker');args.add_argument('--smoke',action='store_true');opt=args.parse_args()
    if opt.worker:return worker(opt.worker)
    if opt.smoke:
        assert json.loads((HERE/'gate_results.json').read_text(encoding='utf-8'))['all_passed']
        data=load_dataset('AQShunyi','O2',2021,smoke=True);d=gpu_data(data)
        job=dict(key='SMOKE_AQShunyi_O2_SUBSPACE',dataset='AQShunyi',scenario='O2',model=CANDIDATE,H=96,seed=2021,group='smoke',diagnostic=False)
        train(job,data,d,smoke=True);return
    assert json.loads((HERE/'gate_results.json').read_text(encoding='utf-8'))['all_passed']
    assert (HERE/'smoke/result.json').exists()
    assert json.loads((OUT/'audit/report_preflight.json').read_text(encoding='utf-8'))['all_passed']
    assert integrity()['unchanged']
    tasks=matrix();start=time.time();lock=OUT/'audit/source_lock.json'
    if lock.exists():assert source_manifest()==json.loads(lock.read_text(encoding='utf-8'))
    else:
        write_json(lock,source_manifest());write_json(OUT/'config.json',CONFIG);write_json(OUT/'matrix.json',tasks)
        write_json(OUT/'environment.json',dict(python=sys.executable,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),gpu_at_start=subprocess.check_output(['nvidia-smi'],text=True),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
        write_json(OUT/'start.json',dict(start_unix=start))
        write_json(OUT/'audit/protocol_lock.json',{name:digest(OUT/name) for name in ['config.json','matrix.json','audit/source_lock.json']})
    states={};fatal=False
    try:
        for tag,job in tasks.items():
            test=OUT/'registry'/f'{tag}.test.json';trainp=OUT/'registry'/f'{tag}.train.json';fail=OUT/'audit'/f'{tag}.failure.json'
            if test.exists() and json.loads(test.read_text(encoding='utf-8')).get('status')=='complete':states[tag]='complete';continue
            if trainp.exists() or test.exists() or fail.exists():
                states[tag]=json.loads(fail.read_text(encoding='utf-8'))['status'] if fail.exists() else 'interrupted_no_retry';continue
            print('START',len(states)+1,len(tasks),tag,flush=True)
            log=OUT/f'{tag}.log'
            with log.open('w',encoding='utf-8') as f:
                process=subprocess.Popen([sys.executable,'-B',str(HERE/'run_experiment.py'),'--worker',tag],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
                watchdog=job['model']=='ChannelTokenFormer' and job['dataset'].startswith('AQBeijing')
                while process.poll() is None:
                    time.sleep(2)
                    if watchdog and time.time()-log.stat().st_mtime>600:
                        process.kill();process.wait()
                        write_json(fail,dict(status='failed_stall',reason='600 seconds without data/epoch/batch heartbeat',**job));break
            if process.returncode==0:states[tag]='complete'
            elif fail.exists() and json.loads(fail.read_text(encoding='utf-8'))['status'].startswith('skipped'):states[tag]=json.loads(fail.read_text(encoding='utf-8'))['status']
            else:states[tag]='failed';fatal=True
            write_json(OUT/'progress.json',dict(completed=sum(v=='complete' for v in states.values()),terminal=len(states),total=25,last_key=tag,elapsed_seconds=time.time()-start,states=states))
            print('FINISH',tag,states[tag],flush=True)
            if fatal:break
    finally:
        intact=integrity();initial=json.loads((HERE/'session.json').read_text(encoding='utf-8'))['start_unix']
        write_json(OUT/'runtime.json',dict(complete=len(states)==25 and all(v=='complete' for v in states.values()),
            actual_trained=sum((OUT/'registry'/f'{t}.train.json').exists() for t in tasks),completed=sum(v=='complete' for v in states.values()),
            terminal=len(states),expected=25,execution_seconds=time.time()-start,total_wall_seconds=time.time()-initial,protected=intact['unchanged'],states=states))
        if len(states)==25 and all(v=='complete' for v in states.values()):
            from report import main as report
            report()
    if fatal:raise RuntimeError('A mandatory task failed; inspect retained ledger. No retries performed.')
if __name__=='__main__':main()
