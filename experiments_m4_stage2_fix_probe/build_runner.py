"""Generate an auditable protocol-only derivative of the original runner."""
from pathlib import Path
HERE=Path(__file__).resolve().parent
s=(HERE/'legacy_runner.py').read_text(encoding='utf-8')
train=s[s.index('def train('):s.index('\ndef evaluate_once(')]
def replace(a,b):
    global train
    assert a in train,a
    train=train.replace(a,b)
replace("s3tag=key(job['dataset'],job['scenario'],job['seed'],'M1_Ch3_Clip');p=OUT/'cache'/f'{s3tag}.pt'\n        prior=json.loads((OUT/'registry'/f'{s3tag}.train.json').read_text(encoding='utf-8'))","directory,prior,_=locked_source((job['dataset'],job['scenario'],job['seed']),'M2_Ch3_SlowBase')\n        s3tag=key(job['dataset'],job['scenario'],job['seed'],'M2_Ch3_SlowBase');p=directory/'cache'/f'{s3tag}.pt'")
replace("warm=digest(p)","warm=digest(p)\n        model.collab.tau_raw.data.copy_(state['collab.tau_raw'].to(model.collab.tau_raw.device))\n        expected_base={k[5:]:v for k,v in state.items() if k.startswith('base.')}\n        assert state_digest(model.base.state_dict())==state_digest(expected_base)\n        assert torch.equal(model.collab.tau_raw.detach().cpu(),state['collab.tau_raw'])")
replace('diagnostic_state=None;stage1_base=None','diagnostic_state=None;stage1_base=None;stage1_best=float("inf");stage1_epoch=None;stage1_state=None;stage2_restore=None;stage1_route=None')
replace('nonlocal best,best_epoch,best_stage,best_state','nonlocal best,best_epoch,best_stage,best_state,stage1_best,stage1_epoch,stage1_state')
replace('improved=val<best','''if stage=='Stage1' and val<stage1_best:
            stage1_best=val;stage1_epoch=epoch;stage1_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        improved=val<best''')
replace('structure=float(sums[2]/max(steps,1)))','''structure=float(sums[2]/max(steps,1)),obs_rec=float(sums[3]/max(steps,1)),
                 stage1_best_epoch=stage1_epoch,lr_groups=[g['lr'] for g in opt.param_groups] if opt is not None else [],
                 route_change_fraction=float((model.collab.memberships().detach().gt(0)!=stage1_route).float().mean().item()) if stage1_route is not None else None)''')
replace("if s4:record(0,'Epoch0',np.zeros(3),0)","opt=None\n    if s4:record(0,'Epoch0',np.zeros(4),0)")
replace("for p in model.base.parameters():p.requires_grad_(epoch==5)","""if epoch==5:
                assert stage1_state is not None
                model.load_state_dict(stage1_state);diagnostic_state=stage1_state
                stage2_restore=state_digest(model.state_dict());assert stage2_restore==state_digest(stage1_state)
                if hasattr(model.collab,'E'):stage1_route=model.collab.memberships().detach().gt(0)
                write_json(OUT/'audit'/f'{tag}.stage2_transition.json',dict(stage1_best_epoch=stage1_epoch,restored_state_sha256=stage2_restore,stage1_best_val_mae=stage1_best))
            for p in model.base.parameters():p.requires_grad_(epoch==5)""")
replace("torch.optim.Adam([\n                {'params':[p for p in model.collab.parameters() if p.requires_grad],'lr':.0008},{'params':model.base.parameters(),'lr':.00015}])","stage2_optimizer(model)")
replace('sums=np.zeros(3)','sums=np.zeros(4)')
replace('else task+penalty.mean()+.15*rec+.005*struct','else task+penalty.mean()+.50*rec+.10*obs_rec+.05*struct')
replace('np.array([task.item(),rec.item(),struct.item()])','np.array([task.item(),rec.item(),struct.item(),obs_rec.item()])')
replace("if job['diagnostic']:diagnostic_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}","# Stage1 diagnostic is the validation-best Stage1 state, set at transition.")
replace('warmstart_m1_sha256=warm','warmstart_m2_sha256=warm,stage1_best_epoch=stage1_epoch,stage1_best_val_mae=stage1_best,stage2_restored_state_sha256=stage2_restore')
replace("f'{tag}.epoch4.pt'","f'{tag}.stage1_best.pt'")
ev=s[s.index('def evaluate_once('):s.index('\ndef cached_data(')].replace('epoch4','stage1_best')
header='''import os,sys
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
'''
footer='''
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
'''
(HERE/'run_experiment.py').write_text(header+train+ev+footer,encoding='utf-8')
print('Wrote protocol derivative')
