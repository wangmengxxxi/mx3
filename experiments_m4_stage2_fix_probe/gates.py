import os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';sys.dont_write_bytecode=True
import json,ast,time,traceback
import numpy as np
import torch
from registry import *
from models import ForecastModel,parameter_counts,correlation_init
from protocol import causal_stream
from run_experiment import setup,seed_all,state_digest,stage2_optimizer,cached_data,gpu_data,train,CONFIG
def equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8))
def inputs(obs,mask,t):
    v=causal_stream(obs,mask)
    return [torch.tensor(a[t-96:t][None],device='cuda') for a in [v[1],v[2],v[4],v[5],v[6]]]
def main():
    setup();result=dict(all_passed=False,checks=[],source_equal={},warmstarts=[]);start=time.time()
    try:
        for name in ['models.py','inherited_models.py','data.py','protocol.py','augmentation.py','ctf_adapter.py']:
            assert digest(HERE/name)==digest(BASE/name);result['source_equal'][name]=digest(HERE/name)
        assert digest(HERE/'legacy_runner.py')==digest(BASE/'run_experiment.py')
        assert len(matrix())==24 and len(primary_family())==9
        # Verify all existing locked Ch3 checkpoints and scoring ledgers; no model evaluation.
        for cell in ALLCELLS:
            for m in ['M1_Ch3_Clip','M2_Ch3_SlowBase']:
                if cell[0]=='AQBeijing66' and cell[2]!=2021:
                    assert not (BASE/'runs/registry'/f'{key(*cell,m)}.train.json').exists();continue
                directory,tr,te=locked_source(cell,m)
                result['warmstarts'].append(dict(cell=cell,model=m,checkpoint_sha256=tr['checkpoint_sha256'],score_sha256=te['score_sha256']))
        for n in [21,66]:
            rng=np.random.default_rng(9);obs=rng.normal(size=(320,n)).astype(np.float32);mask=rng.random(obs.shape)>.2
            mask[100:280,0]=False;obs[~mask]=0;changed=obs.copy();changed[240:]=99999;cm=mask.copy();cm[240:]=~cm[240:]
            for a,b in zip(causal_stream(obs,mask),causal_stream(changed,cm)):assert a[:240].tobytes()==b[:240].tobytes()
            emb,corr=correlation_init(obs[:150],2021)
            for kind in ['M4_Dense_Exact','M4_Cluster_Hard','M4_Cluster_Full']:
                seed_all();model=ForecastModel(n,kind,emb,corr,2021).cuda().eval();counts=parameter_counts(model)
                if n==66:
                    expected=(4422,53132) if kind=='M4_Dense_Exact' else (2530,77112)
                    assert (counts['total_relation_parameters'],counts['collaborator_parameters'])==expected
                # Same constructor/source plus exact initial tensor hashes against independently re-created model.
                seed_all();reference=ForecastModel(n,kind,emb,corr,2021).cuda().eval();assert state_digest(model.state_dict())==state_digest(reference.state_dict());del reference
                aa=inputs(obs,mask,240);bb=inputs(changed,cm,240)
                with torch.no_grad():
                    pred=model.predict_causal(*aa)[0];equal(pred,model.predict_causal(*bb)[0])
                    batch=[v.repeat(2,1,1) for v in aa];p=model.predict_causal(*batch)[0];batch[0][1:]=99999;equal(p[0],model.predict_causal(*batch)[0][0])
                opt=stage2_optimizer(model);assert [g['lr'] for g in opt.param_groups]==[5e-5,2e-4,1e-4] and opt.defaults['eps']==1e-5
                result['checks'].append(dict(n=n,model=kind,future_byte_error=0,cross_origin_byte_error=0,**counts))
                del model,opt;torch.cuda.empty_cache()
        # Real same-key M2 inheritance, all three variants, without a gradient update.
        cell=('AQBeijing66','O2',2021);directory,tr,_=locked_source(cell,'M2_Ch3_SlowBase')
        state=torch.load(directory/'cache'/f'{key(*cell,"M2_Ch3_SlowBase")}.pt',map_location='cpu',weights_only=True)
        data=cached_data(dict(dataset=cell[0],scenario=cell[1],seed=cell[2]))
        for kind in ['M4_Dense_Exact','M4_Cluster_Hard','M4_Cluster_Full']:
            seed_all();model=ForecastModel(66,kind,data['embedding'],data['corr'],2021).cuda()
            base={k[5:]:v for k,v in state.items() if k.startswith('base.')};model.base.load_state_dict(base);model.collab.tau_raw.data.copy_(state['collab.tau_raw'].cuda())
            assert state_digest(model.base.state_dict())==state_digest(base);equal(model.collab.tau_raw.cpu(),state['collab.tau_raw'])
            result['checks'].append(dict(model=kind,m2_base_hash=state_digest(base),m2_tau_hash=state_digest({'tau_raw':state['collab.tau_raw']})))
            del model;torch.cuda.empty_cache()
        # Smoke sees train/validation prefixes only. No test evaluator is called.
        stop=data['val_end']
        for k,v in list(data.items()):
            if isinstance(v,np.ndarray) and v.ndim>=1 and v.shape[0]==len(data['obs']) and k!='obs':data[k]=v[:stop].copy()
        data['obs']=data['obs'][:stop].copy();assert len(data['clean'])==stop
        job=dict(key='SMOKE_M4_Cluster_Full',dataset=cell[0],scenario=cell[1],seed=2021,model='M4_Cluster_Full',H=96,group='smoke',diagnostic=False)
        model,selection=train(job,data,gpu_data(data),smoke=True)
        assert selection['epochs']==1 and selection['warmstart_m2_sha256']==tr['checkpoint_sha256']
        result['smoke']=dict(epochs=1,test_access=False,selection=selection)
        write_json(OUT/'preregistered_protocol.json',CONFIG)
        result['all_passed']=True
    except Exception:
        result['error']=traceback.format_exc();raise
    finally:
        result['seconds']=time.time()-start;write_json(HERE/'gate_results.json',result)
if __name__=='__main__':main()
