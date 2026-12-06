import os,sys
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
from legacy_runner import *
import legacy_runner as legacy
from registry import BASE,locked_source,ALLCELLS
CONFIG=dict(legacy.CONFIG)
CONFIG.update(expected_unique=24,warmstart='locked same-cell M2 base + tau_raw; exact M1/M2 prerequisite rules',
 stage2_relation_lr=5e-5,stage2_collab_lr=2e-4,stage2_base_lr=1e-4,stage2_eps=1e-5,
 stage2_loss='task+penalty.mean()+.50*rec+.10*obs_rec+.05*struct',
 stage2_restore='validation-best Stage1 before joint Adam; retain Epoch0 as final candidate',
 diagnostic='fixed validation-best Stage1; same sole test session; never selected by test',
 primary_family=primary_family(),bootstrap=dict(replicates=10000,block_steps=384,seed=7042026,
 method='paired circular moving blocks, shared origins across models and seeds within dataset/scenario; equal cell weights',
 p='plus-one bootstrap sign-tail about preregistered boundary; one-sided superiority/noninferiority, two-sided F2 fault/healthy',holm_family_size=9),
 decisions=dict(F1_rec='max Stage2 training rec / restored Stage1 epoch rec < 2 (descriptive, augmentation varies)',
 F1_dense_relative_tolerance=.015,F2_dense_relative_tolerance=.01,F4_M2_healthy_relative_tolerance=.005,
 F5='fault superiority Holm p<.05, mean active clusters higher; coupling descriptive, Weather not applicable'))
def stage2_optimizer(model):
    rel=[];other=[]
    for name,p in model.collab.named_parameters():(rel if name in ['E','P','A','gamma'] else other).append(p)
    assert len(rel)==(3 if hasattr(model.collab,'E') else 2)
    opt=torch.optim.Adam([{'params':rel,'lr':5e-5,'name':'relation'}, {'params':other,'lr':2e-4,'name':'continuous'}, {'params':model.base.parameters(),'lr':1e-4,'name':'base'}],eps=1e-5)
    assert sum(p.numel() for g in opt.param_groups for p in g['params'])==sum(p.numel() for p in model.parameters())
    return opt
def train(job,data,d,smoke=False):
    tag=job['key'];token=None if smoke else reserve(tag,'train',job)
    seed_all(job['seed']);start=time.perf_counter();kind=job['model'];s4=kind in TWO_STAGE
    if kind=='B3_CrossRidge_DUET':
        imputed,fit=cross_ridge(data);d['ridge']=torch.as_tensor(imputed,device='cuda')
        write_json(OUT/'audit'/f'{tag}.ridge.json',fit)
    model=make_model(job,data);counts=parameter_counts(model)
    tr,va,_,bs=STRIDES[job['dataset']]
    ids=torch.arange(96,data['train_end']-96+1,tr,device='cuda');vi=torch.arange(data['train_end'],data['val_end']-96+1,va,device='cuda')
    warm=None
    if s4:
        directory,prior,_=locked_source((job['dataset'],job['scenario'],job['seed']),'M2_Ch3_SlowBase')
        s3tag=key(job['dataset'],job['scenario'],job['seed'],'M2_Ch3_SlowBase');p=directory/'cache'/f'{s3tag}.pt'
        assert prior['status']=='locked' and digest(p)==prior['checkpoint_sha256']
        state=torch.load(p,map_location='cpu',weights_only=True);model.base.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('base.')});warm=digest(p)
        model.collab.tau_raw.data.copy_(state['collab.tau_raw'].to(model.collab.tau_raw.device))
        expected_base={k[5:]:v for k,v in state.items() if k.startswith('base.')}
        assert state_digest(model.base.state_dict())==state_digest(expected_base)
        assert torch.equal(model.collab.tau_raw.detach().cpu(),state['collab.tau_raw'])
    initial_base=state_digest(model.base.state_dict()) if s4 else None
    if s4 and hasattr(model.collab,'gamma'):
        write_json(OUT/'audit'/f'{tag}.initial_gate.json',dict(columns=data['columns'],gate=model.collab.gamma.sigmoid().detach().cpu().tolist()))
    diagnostic_state=None;stage1_base=None;stage1_best=float("inf");stage1_epoch=None;stage1_state=None;stage2_restore=None;stage1_route=None
    best=float('inf');best_epoch=-1;best_stage=None;best_state=None;bad=0
    torch.cuda.reset_peak_memory_stats()
    def record(epoch,stage,sums,steps):
        nonlocal best,best_epoch,best_stage,best_state,stage1_best,stage1_epoch,stage1_state
        model.eval();error=count=0.
        with torch.no_grad():
            for origins in vi.split(bs):
                pred=model(*inputs(d,origins,kind))[0];target=windows(d['labels'],origins,96);valid=target.isfinite()
                error+=(pred[valid]-target[valid]).abs().sum().item();count+=int(valid.sum())
        val=error/count;assert np.isfinite(val)
        if stage=='Stage1' and val<stage1_best:
            stage1_best=val;stage1_epoch=epoch;stage1_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        improved=val<best
        if improved:
            best=val;best_epoch=epoch;best_stage=stage;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        row=dict(key=tag,epoch=epoch,stage=stage,val_mae=val,best_epoch=best_epoch,seconds=time.perf_counter()-start,
                 task=float(sums[0]/max(steps,1)),rec=float(sums[1]/max(steps,1)),structure=float(sums[2]/max(steps,1)),obs_rec=float(sums[3]/max(steps,1)),
                 stage1_best_epoch=stage1_epoch,lr_groups=[g['lr'] for g in opt.param_groups] if opt is not None else [],
                 route_change_fraction=float((model.collab.memberships().detach().gt(0)!=stage1_route).float().mean().item()) if stage1_route is not None else None)
        path=HERE/'smoke/epochs.jsonl' if smoke else OUT/'epochs.jsonl'
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print('EPOCH',json.dumps(row),flush=True)
        return improved
    opt=None
    if s4:record(0,'Epoch0',np.zeros(4),0)
    opt=None if s4 else torch.optim.Adam(model.parameters(),lr=.001)
    for epoch in range(1,2 if smoke else 13 if s4 else 16):
        stage='Stage1' if s4 and epoch<=4 else 'Stage2' if s4 else 'Base'
        if s4 and epoch in (1,5):
            if epoch==5:
                assert stage1_state is not None
                model.load_state_dict(stage1_state);diagnostic_state=stage1_state
                stage2_restore=state_digest(model.state_dict());assert stage2_restore==state_digest(stage1_state)
                if hasattr(model.collab,'E'):stage1_route=model.collab.memberships().detach().gt(0)
                write_json(OUT/'audit'/f'{tag}.stage2_transition.json',dict(stage1_best_epoch=stage1_epoch,restored_state_sha256=stage2_restore,stage1_best_val_mae=stage1_best))
            for p in model.base.parameters():p.requires_grad_(epoch==5)
            opt=torch.optim.Adam([p for p in model.collab.parameters() if p.requires_grad],lr=.002) if epoch==1 else stage2_optimizer(model)
            bad=0
        model.train()
        if stage=='Stage1':model.base.eval()
        sums=np.zeros(4);steps=0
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
            loss=rec+.15*obs_rec+.05*struct if stage=='Stage1' else task+penalty.mean()+.50*rec+.10*obs_rec+.05*struct
            assert torch.isfinite(loss),tag
            if loss.requires_grad:
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            sums+=np.array([task.item(),rec.item(),struct.item(),obs_rec.item()]);steps+=1
            if kind=='ChannelTokenFormer' and bi%50==0:print('HEARTBEAT',tag,epoch,bi,flush=True)
        if s4 and epoch==4:
            stage1_base=state_digest(model.base.state_dict());assert stage1_base==initial_base
            # Stage1 diagnostic is the validation-best Stage1 state, set at transition.
        improved=record(epoch,stage,sums,steps)
        if stage!='Stage1':
            bad=0 if improved else bad+1
            if bad>=(3 if s4 else 4):break
    model.load_state_dict(best_state);model.eval().requires_grad_(False);torch.cuda.synchronize()
    selection=dict(status='locked',**job,train_count=1,best_epoch=best_epoch,selected_stage=best_stage,best_validation_mae=best,epochs=epoch,
        train_seconds=time.perf_counter()-start,peak_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
        peak_reserved_mb=torch.cuda.max_memory_reserved()/1024**2,train_windows=len(ids),val_windows=len(vi),warmstart_m2_sha256=warm,stage1_best_epoch=stage1_epoch,stage1_best_val_mae=stage1_best,stage2_restored_state_sha256=stage2_restore,**counts)
    if smoke:
        write_json(HERE/'smoke/result.json',selection);return model,selection
    path=OUT/'cache'/f'{tag}.pt';torch.save(best_state,path);selection['checkpoint_sha256']=digest(path)
    selection.update(initial_base_sha256=initial_base,stage1_base_sha256=stage1_base,diagnostic_state_sha256=None,main_state_sha256=state_digest(best_state))
    if job['diagnostic']:
        assert diagnostic_state is not None
        dp=OUT/'cache'/f'{tag}.stage1_best.pt';torch.save(diagnostic_state,dp)
        selection.update(diagnostic_checkpoint_sha256=digest(dp),diagnostic_state_sha256=state_digest(diagnostic_state))
    write_json(token,selection)
    if kind in ['M4_Cluster_Full','M4_Cluster_Hard']:
        df=pd.DataFrame(model.collab.memberships().detach().cpu().numpy(),index=data['columns'],columns=[f'cluster_{i+1}' for i in range(model.collab.k)])
        df['g_gate']=model.collab.gamma.sigmoid().detach().cpu().numpy();df.to_csv(OUT/'memberships'/f'{tag}.csv')
    return model,selection
def evaluate_once(model,job,data,d):
    tag=job['key'];selection=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'))
    assert selection['status']=='locked' and digest(OUT/'cache'/f'{tag}.pt')==selection['checkpoint_sha256']
    same=job['diagnostic'] and selection['main_state_sha256']==selection['diagnostic_state_sha256']
    diag_model=None
    if job['diagnostic']:
        dp=OUT/'cache'/f'{tag}.stage1_best.pt';assert digest(dp)==selection['diagnostic_checkpoint_sha256']
        if not same:
            diag_model=make_model(job,data)
            diag_model.load_state_dict(torch.load(dp,map_location='cpu',weights_only=True));diag_model.eval().requires_grad_(False)
    token=reserve(tag,'test',dict(**job,checkpoint_sha256=selection['checkpoint_sha256'],diagnostic_checkpoint_sha256=selection.get('diagnostic_checkpoint_sha256'),diagnostic_reuses_main=same))
    ids=np.arange(data['val_end'],len(data['obs'])-96+1,STRIDES[job['dataset']][2]);start=time.perf_counter()
    parts={'main':[],'stage1_best':[]};channels={k:np.zeros((len(data['columns']),8)) for k in parts};seconds={k:0. for k in parts}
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
                tick=time.perf_counter();diag=diag_model.predict_causal(*args);torch.cuda.synchronize();seconds['stage1_best']+=time.perf_counter()-tick;consume(diag,batch,'stage1_best')
    if same:parts['stage1_best']=parts['main'];channels['stage1_best']=channels['main'];seconds['stage1_best']=0.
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
    main=save('main');diagnostic=save('stage1_best') if job['diagnostic'] else None
    write_json(token,dict(status='complete',train_count=1,test_passes=1,origin_predictions=len(ids),diagnostic_origin_predictions=len(ids) if diag_model is not None else 0,
        checkpoint_sha256=selection['checkpoint_sha256'],diagnostic_checkpoint_sha256=selection.get('diagnostic_checkpoint_sha256'),diagnostic_reuses_main=same,
        diagnostic_result=diagnostic,**main))
    print('TEST_LOCKED',tag,main['metrics']['mse'],main['metrics']['fault_mse'],flush=True)

def cached_data(job):
    name=f"{job['dataset']}__{job['scenario']}__seed{job['seed']}"
    old=BASE/'data_cache'/f'{name}.pt'
    if old.exists():
        saved=json.loads(old.with_suffix('.json').read_text(encoding='utf-8'));assert digest(old)==saved['cache_sha256']
        return torch.load(old,map_location='cpu',weights_only=False)
    return legacy.cached_data(job)
def worker(tag):
    setup();job=matrix()[tag]
    assert source_manifest()==json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
    try:
        data=cached_data(job);d=gpu_data(data)
        if job['group']=='prerequisite':
            model,_=legacy.train(job,data,d);legacy.evaluate_once(model,job,data,d)
        else:
            model,_=train(job,data,d);evaluate_once(model,job,data,d)
    except Exception:
        write_json(OUT/'audit'/f'{tag}.failure.json',dict(status='failed',error=traceback.format_exc(),**job));raise
def main():
    setup();parser=argparse.ArgumentParser();parser.add_argument('--worker');args=parser.parse_args()
    if args.worker:return worker(args.worker)
    assert json.loads((HERE/'gate_results.json').read_text(encoding='utf-8'))['all_passed']
    assert not (OUT/'audit/source_lock.json').exists(),'No automatic restart or retry'
    write_json(OUT/'audit/source_lock.json',source_manifest());write_json(OUT/'config.json',CONFIG);write_json(OUT/'matrix.json',matrix())
    write_json(OUT/'environment.json',dict(python=sys.executable,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),gpu_at_start=subprocess.check_output(['nvidia-smi'],text=True)))
    states={};start=time.time()
    try:
        for tag,job in matrix().items():
            assert not (OUT/'registry'/f'{tag}.train.json').exists()
            print('START',len(states)+1,24,tag,flush=True)
            with (OUT/f'{tag}.log').open('w',encoding='utf-8') as log:
                p=subprocess.run([sys.executable,'-B',str(HERE/'run_experiment.py'),'--worker',tag],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
            states[tag]='complete' if p.returncode==0 else 'failed'
            write_json(OUT/'progress.json',dict(completed=sum(v=='complete' for v in states.values()),total=24,last_key=tag,elapsed_seconds=time.time()-start,states=states))
            print('FINISH',tag,states[tag],flush=True)
            if p.returncode:raise RuntimeError('Retained failed token; no retries permitted: '+tag)
    finally:
        intact=integrity()
        write_json(OUT/'runtime.json',dict(complete=len(states)==24 and all(v=='complete' for v in states.values()),execution_seconds=time.time()-start,states=states,protected=intact['unchanged']))
    assert intact['unchanged']
if __name__=='__main__':main()
