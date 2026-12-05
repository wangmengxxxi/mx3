import os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
os.environ['MPLCONFIGDIR']=str(__import__('pathlib').Path(__file__).resolve().parent/'runs/mpl_cache')
sys.dont_write_bytecode=True
import json,time,random,traceback,argparse,subprocess
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from registry import HERE,ROOT,OUT,write_json,digest,key,reserve,matrix,source_manifest,integrity
from models import ForecastModel,COLLAB,FFILL,ALIGN,parameter_counts
from ctf_adapter import CTF
from data import load_dataset,cross_ridge,STRIDES
from protocol import causal_stream
from augmentation import augment

CONFIG=dict(L=96,H=96,seed=2021,width=512,epochs=15,patience=4,lr=.001,optimizer='Adam',clip=5.,
    stage1_epochs=4,stage1_lr=.002,stage2_epochs=8,stage2_collab_lr=.0008,stage2_base_lr=.00015,stage2_patience=3,
    selection='minimum val_mae across Epoch0/Stage1/Stage2; strict improvement, earliest tie',
    stage1_loss='rec + .15 observed_rec + .05 structure',stage2_loss='task+penalty+.15 rec+.05 align+.005 structure',
    loss='finite-label L1',align='smooth_l1 transformer + smooth_l1 pre_head; shared stop-gradient clean training teacher',
    augmentation=dict(probability=.5,block=[32,96],shared_rng='2021 + epoch*100000 + batch_index, independent of model RNG'),
    strides=STRIDES,lowrank='U=sigmoid(gamma)*softmax(E@P.T/0.2); exact same parameters and K-group convolution; structure=0',
    hard='prob=hard-soft.detach()+soft; cosine temperature=.2; structure enabled',
    random='orthogonal E/P frozen, structure=0',slow='192 effective observations, inherited causal statistics',
    ridge=dict(alpha=10.,target='finite clean training labels with eff target true',predictors='online peer repair and missing indicators; exclude own channel'),
    ctf=dict(patch_len=16,d_model=128,d_ff=256,heads=4,layers=2,keep_prob=.8,dropout=.1,activation='gelu',factor=1,
             corrected_global_readout=True,per_sample_masks=True,normalization='official all positions including zero-coded missing',skip='66-channel OOM or no epoch/data progress for 600 seconds'),
    realblock=dict(block=[48,144],rate=.2,seed=2021,test_only=True),
    bootstrap=dict(replicates=2000,block_steps=384,method='circular paired moving block',aggregate='equal-weight cells relative reductions',
                   p='two-sided sign-tail plus-one bootstrap probability',holm='separate predeclared A1/A2/A3/A4 families including aggregate and individual comparisons'),
    physical_bootstrap='resample six original station IDs with replacement; exclude pairs with identical original ID; reject/resample <2 unique IDs; paired across models',
    criteria=dict(J1='B2: mean mse gain>3%, fault gain>8%, both CI lower>0; Holm for formal significance',
        J2='each B3/available CTF baseline: majority mse wins and mean fault gain CI lower>0; Holm',
        J3a='each Dense/LowRank comparator: mean mse OR fault gain>0 with positive CI and Holm',
        J3b='mean mse OR fault gain>0 vs Hard; qualitative overlap shown but cannot rescue numeric failure',
        J4='each N66 cell: relation saving>=35%, mse degradation<=1%, paired station margin difference CI>0 and Holm',
        J5='deduplicated A1/A2 units: mean healthy deterioration vs S3<=1%',
        J6='ClipOnly and AlignOnly each mean relative mse gain>0 vs B1; S3 lowest equal-cell mean mse',
        J7='RealBlock: mse and fault significantly better than S3 and B2, all four positive CIs and Holm'),
    timing='no wall-clock cap; no matrix/epochs/width/origin reduction',expected_unique=58)

def setup():
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def seed_all(seed=2021):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def windows(x,ids,H=None):
    offsets=torch.arange(-96,0,device=x.device) if H is None else torch.arange(H,device=x.device)
    return x[ids[:,None]+offsets]
def input_keys(kind):
    first='obs' if kind=='ChannelTokenFormer' else 'ridge' if kind=='B3_Impute_CrossRidge_DUET' else 'ffill' if kind in FFILL else 'repair'
    return [first,'eff','gap','slow_mu','slow_scale']
def inputs(d,ids,kind):return tuple(windows(d[k],ids) for k in input_keys(kind))
def gpu_data(data):
    keys=['obs','ffill','repair','eff','gap','slow_mu','slow_scale']
    d={k:torch.as_tensor(data[k],device='cuda') for k in keys}
    te=data['train_end'];ve=data['val_end']
    clean=data['clean'][:te]
    d['teacher']=torch.as_tensor(causal_stream(np.nan_to_num(clean),np.isfinite(clean))[0],device='cuda')
    d['labels']=torch.as_tensor(data['clean'][:ve],device='cuda')
    return d
def make_model(job,data):
    n=len(data['columns']);kind=job['model']
    return (CTF(n,STRIDES[job['dataset']][3]) if kind=='ChannelTokenFormer' else ForecastModel(n,kind,data['embedding'],data['corr'])).cuda()
def augmented(args,d,origins,epoch,batch_index):
    ix=origins-97;available=ix>=0;ix=ix.clamp_min(0);bounds=[]
    for k,default in [('repair',0.),('gap',0.),('slow_mu',0.),('slow_scale',1.)]:
        a=d[k][ix,None].clone();a[~available]=default;bounds.append(a)
    state=np.random.get_state();np.random.seed(2021+epoch*100000+batch_index)
    try:return augment(*args,*bounds,.5)
    finally:np.random.set_state(state)
def train(job,data,d,smoke=False):
    tag=job['key'];token=None if smoke else reserve(tag,'train',job)
    seed_all();start=time.perf_counter();kind=job['model'];s4=kind in COLLAB
    if kind=='B3_Impute_CrossRidge_DUET':
        imputed,fit=cross_ridge(data);d['ridge']=torch.as_tensor(imputed,device='cuda')
        write_json(OUT/'audit'/f'{tag}.ridge.json',fit)
    model=make_model(job,data);counts=parameter_counts(model)
    tr,va,_,bs=STRIDES[job['dataset']]
    ids=torch.arange(96,data['train_end']-96+1,tr,device='cuda');vi=torch.arange(data['train_end'],data['val_end']-96+1,va,device='cuda')
    warm=None
    if s4:
        s3tag=key(job['dataset'],job['scenario'],'S3_Base');p=OUT/'cache'/f'{s3tag}.pt'
        prior=json.loads((OUT/'registry'/f'{s3tag}.train.json').read_text(encoding='utf-8'))
        assert prior['status']=='locked' and digest(p)==prior['checkpoint_sha256']
        state=torch.load(p,map_location='cpu',weights_only=True);model.base.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('base.')});warm=digest(p)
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
                 task=float(sums[0]/max(steps,1)),rec=float(sums[1]/max(steps,1)),align=float(sums[2]/max(steps,1)),structure=float(sums[3]/max(steps,1)))
        path=HERE/'smoke/epochs.jsonl' if smoke else OUT/'epochs.jsonl'
        with path.open('a',encoding='utf-8') as f:f.write(json.dumps(row)+'\n')
        print('EPOCH',json.dumps(row),flush=True)
        return improved
    if s4:record(0,'Epoch0',np.zeros(4),0)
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
        sums=np.zeros(4);steps=0
        # Dedicated order generator prevents architecture-dependent RNG changing training windows.
        gen=torch.Generator(device='cuda').manual_seed(2021+epoch)
        for bi,batch in enumerate(torch.randperm(len(ids),device='cuda',generator=gen).split(bs)):
            origins=ids[batch];args=inputs(d,origins,kind)
            if s4 or kind=='B2_DUET_MaskAug':args=augmented(args,d,origins,epoch,bi)
            opt.zero_grad(set_to_none=True);zero=args[0].sum()*0;task=rec=align=struct=obs_rec=penalty=zero
            if stage=='Stage1':collab=model.collab(*args)[1]
            else:
                pred,feat,pre,penalty,collab,_=model(*args);target=windows(d['labels'],origins,96);valid=target.isfinite()
                task=F.l1_loss(pred[valid],target[valid])
                if kind in ALIGN:
                    model.base.eval()
                    with torch.no_grad():_,tf,tp,_=model.base(windows(d['teacher'],origins))
                    model.base.train();align=F.smooth_l1_loss(feat,tf)+F.smooth_l1_loss(pre,tp)
            if s4:
                target=windows(d['labels'],origins);ok=target.isfinite();rm=ok&~args[1];om=ok&args[1]
                rec=F.smooth_l1_loss(collab[rm],target[rm]) if rm.any() else zero
                obs_rec=F.smooth_l1_loss(collab[om],target[om]) if om.any() else zero
                struct=model.collab.structure_loss()
            loss=rec+.15*obs_rec+.05*struct if stage=='Stage1' else task+penalty.mean()+.15*rec+.05*align+.005*struct
            assert torch.isfinite(loss),tag
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);opt.step()
            sums+=np.array([task.item(),rec.item(),align.item(),struct.item()]);steps+=1
            if kind=='ChannelTokenFormer' and bi%50==0:print('HEARTBEAT',tag,epoch,bi,flush=True)
        improved=record(epoch,stage,sums,steps)
        if stage!='Stage1':
            bad=0 if improved else bad+1
            if bad>=(3 if s4 else 4):break
    model.load_state_dict(best_state);model.eval().requires_grad_(False);torch.cuda.synchronize()
    selection=dict(status='locked',**job,train_count=1,best_epoch=best_epoch,selected_stage=best_stage,best_validation_mae=best,epochs=epoch,
        train_seconds=time.perf_counter()-start,peak_memory_mb=torch.cuda.max_memory_allocated()/1024**2,
        peak_reserved_mb=torch.cuda.max_memory_reserved()/1024**2,train_windows=len(ids),val_windows=len(vi),warmstart_s3_sha256=warm,**counts)
    if smoke:
        write_json(HERE/'smoke/result.json',selection);return model,selection
    path=OUT/'cache'/f'{tag}.pt';torch.save(best_state,path);selection['checkpoint_sha256']=digest(path);write_json(token,selection)
    if kind in ['S4_Cluster_Full','A3_LowRank_PlusConv','A4_Cluster_Hard','A5_Cluster_Random']:
        df=pd.DataFrame(model.collab.memberships().detach().cpu().numpy(),index=data['columns'],columns=[f'cluster_{i+1}' for i in range(model.collab.k)])
        df['g_gate']=model.collab.gamma.sigmoid().detach().cpu().numpy();df.to_csv(OUT/'memberships'/f'{tag}.csv')
    return model,selection

def evaluate_once(model,job,data,d):
    tag=job['key'];selection=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'))
    assert selection['status']=='locked' and digest(OUT/'cache'/f'{tag}.pt')==selection['checkpoint_sha256']
    token=reserve(tag,'test',dict(**job,checkpoint_sha256=selection['checkpoint_sha256']))
    ids=np.arange(data['val_end'],len(data['obs'])-96+1,STRIDES[job['dataset']][2]);parts=[];start=time.perf_counter()
    ch=np.zeros((len(data['columns']),8));real=job['scenario']=='RealBlock'
    with torch.no_grad():
        for batch in np.array_split(ids,max(1,int(np.ceil(len(ids)/32)))):
            origins=torch.as_tensor(batch,device='cuda');out=model.predict_causal(*inputs(d,origins,job['model']))
            pred=out[0].cpu().numpy().astype(np.float64);assert np.isfinite(pred).all()
            target=data['clean'][batch[:,None]+np.arange(96)].astype(np.float64);valid=np.isfinite(target)
            error=np.where(valid,pred-target,0.);squared=error**2
            fault=data['blocked'][batch-1] & (data['maskgap'][batch-1]>=24)
            eligible=fault & valid.all(1) if real else fault
            fv=valid & eligible[:,None,:];hv=valid & ~fault[:,None,:]
            recse=np.zeros(len(batch));reccount=np.zeros(len(batch))
            if real:
                hist=batch[:,None]+np.arange(-96,0);truth=data['clean'][hist].astype(np.float64)
                rv=data['blocked'][hist]&np.isfinite(truth)
                restored=out[5].cpu().numpy().astype(np.float64);assert np.isfinite(restored).all()
                re=np.where(rv,restored-truth,0.)**2;recse=re.sum((1,2));reccount=rv.sum((1,2))
            parts.append(np.stack([batch,squared.sum((1,2)),np.abs(error).sum((1,2)),valid.sum((1,2)),
                (squared*fv).sum((1,2)),fv.sum((1,2)),(squared*hv).sum((1,2)),hv.sum((1,2)),recse,reccount],1))
            ch+=np.stack([squared.sum((0,1)),np.abs(error).sum((0,1)),valid.sum((0,1)),(squared*fv).sum((0,1)),fv.sum((0,1)),
                          (squared*hv).sum((0,1)),hv.sum((0,1)),eligible.sum(0)],1)
    a=np.concatenate(parts);total=a[:,1:].sum(0);path=OUT/'scores'/f'{tag}.csv'
    pd.DataFrame(a,columns=['origin','se','ae','count','fault_se','fault_count','healthy_se','healthy_count','rec_se','rec_count']).to_csv(path,index=False)
    cp=OUT/'scores'/f'{tag}.channels.csv';pd.DataFrame(ch,index=data['columns'],columns=['se','ae','count','fault_se','fault_count','healthy_se','healthy_count','fault_origins']).to_csv(cp)
    metrics=dict(**job,mse=total[0]/total[2],mae=total[1]/total[2],fault_mse=total[3]/total[4] if total[4] else None,
        healthy_mse=total[5]/total[6] if total[6] else None,reconstruction_mse=total[7]/total[8] if total[8] else None,
        fault_count=int(total[4]),healthy_count=int(total[6]),scored_points=int(total[2]),reconstruction_count=int(total[8]),origins=len(ids),test_seconds=time.perf_counter()-start)
    write_json(token,dict(status='complete',train_count=1,test_passes=1,origin_predictions=len(ids),score_sha256=digest(path),channel_score_sha256=digest(cp),checkpoint_sha256=selection['checkpoint_sha256'],metrics=metrics))
    print('TEST_LOCKED',tag,metrics['mse'],metrics['fault_mse'],flush=True)

def cached_data(job):
    name=f"{job['dataset']}__{job['scenario']}";p=HERE/'data_cache'/f'{name}.pt';meta=HERE/'data_cache'/f'{name}.json'
    if p.exists():
        saved=json.loads(meta.read_text(encoding='utf-8'));assert digest(p)==saved['cache_sha256']
        return torch.load(p,map_location='cpu',weights_only=False)
    data=load_dataset(job['dataset'],job['scenario']);torch.save(data,p)
    write_json(meta,dict(**data['metadata'],cache_sha256=digest(p)));return data
def worker(tag):
    setup();job=matrix()[tag]
    locked=json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'));assert source_manifest()==locked
    try:
        data=cached_data(job);print('DATA_READY',tag,flush=True);d=gpu_data(data)
        model,_=train(job,data,d);evaluate_once(model,job,data,d)
    except Exception as e:
        allowed=job['model']=='ChannelTokenFormer' and job['dataset'].startswith('AQBeijing') and ('out of memory' in str(e).lower() or isinstance(e,torch.cuda.OutOfMemoryError))
        write_json(OUT/'audit'/f'{tag}.failure.json',dict(status='skipped_oom' if allowed else 'failed',error=traceback.format_exc(),**job))
        raise
def main():
    setup();args=argparse.ArgumentParser();args.add_argument('--worker');args.add_argument('--smoke',action='store_true');opt=args.parse_args()
    if opt.worker:return worker(opt.worker)
    if opt.smoke:
        assert json.loads((HERE/'gate_results.json').read_text(encoding='utf-8'))['all_passed']
        data=load_dataset('AQShunyi','O2',smoke=True);d=gpu_data(data)
        job=dict(key='SMOKE_AQShunyi_O2_B2',dataset='AQShunyi',scenario='O2',model='B2_DUET_MaskAug',H=96,seed=2021,task_groups=['smoke'])
        train(job,data,d,smoke=True);return
    assert json.loads((HERE/'gate_results.json').read_text(encoding='utf-8'))['all_passed']
    assert (HERE/'smoke/result.json').exists()
    tasks=matrix();start=time.time();lock=OUT/'audit/source_lock.json'
    if lock.exists():assert source_manifest()==json.loads(lock.read_text(encoding='utf-8'))
    else:
        write_json(lock,source_manifest());write_json(OUT/'config.json',CONFIG);write_json(OUT/'matrix.json',tasks)
        write_json(OUT/'environment.json',dict(python=sys.executable,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()))
        write_json(OUT/'start.json',dict(start_unix=start))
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
                        write_json(fail,dict(status='skipped_stall',reason='600 seconds without data/epoch/batch heartbeat',**job));break
            if process.returncode==0:states[tag]='complete'
            elif fail.exists() and json.loads(fail.read_text(encoding='utf-8'))['status'].startswith('skipped'):states[tag]=json.loads(fail.read_text(encoding='utf-8'))['status']
            else:states[tag]='failed';fatal=True
            write_json(OUT/'progress.json',dict(completed=sum(v=='complete' for v in states.values()),terminal=len(states),total=58,last_key=tag,elapsed_seconds=time.time()-start,states=states))
            print('FINISH',tag,states[tag],flush=True)
            if fatal:break
    finally:
        intact=integrity();initial=json.loads((HERE/'session.json').read_text(encoding='utf-8'))['start_unix']
        write_json(OUT/'runtime.json',dict(complete=len(states)==58 and all(v=='complete' or v.startswith('skipped') for v in states.values()),
            actual_trained=sum((OUT/'registry'/f'{t}.train.json').exists() for t in tasks),completed=sum(v=='complete' for v in states.values()),
            terminal=len(states),expected=58,execution_seconds=time.time()-start,total_wall_seconds=time.time()-initial,protected=intact['unchanged'],states=states))
        from report import main as report
        report()
    if fatal:raise RuntimeError('A mandatory task failed; inspect retained ledger. No retries performed.')
if __name__=='__main__':main()
