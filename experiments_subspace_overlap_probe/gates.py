import os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';sys.dont_write_bytecode=True
import json,time,traceback,ast
import numpy as np
import torch
from registry import HERE,OUT,BASE,CANDIDATE,HARD,CAPACITY,matrix,key,digest,write_json
from models import ForecastModel,correlation_init,parameter_counts
from protocol import causal_stream
from run_experiment import setup,seed_all,state_digest,make_model,augmented

def equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8))

def args_from(obs,mask,t):
    s=causal_stream(obs,mask)
    return [torch.tensor(v[t-96:t][None],device='cuda') for v in [s[1],s[2],s[4],s[5],s[6]]]

def main():
    setup();start=time.time();result=dict(all_passed=False,synthetic=[],real_initialization=[],source_checks={})
    try:
        from pooling_checks import check_pooling
        result['pooling_checks']=check_pooling()
        tasks=matrix();assert len(tasks)==25 and sum(j['diagnostic'] for j in tasks.values())==17
        # Training/scoring functions preserve the locked equations and all origin rules.
        old=ast.parse((BASE/'run_experiment.py').read_text(encoding='utf-8'));new=ast.parse((HERE/'run_experiment.py').read_text(encoding='utf-8'))
        for name in ['setup','seed_all','state_digest','windows','input_keys','inputs','gpu_data','augmented','evaluate_once']:
            aa=next(n for n in old.body if isinstance(n,ast.FunctionDef) and n.name==name)
            bb=next(n for n in new.body if isinstance(n,ast.FunctionDef) and n.name==name)
            assert ast.dump(aa)==ast.dump(bb),name
        for name in ['augmentation.py','protocol.py','data.py']:assert digest(HERE/name)==digest(BASE/name)
        result['source_checks']=dict(inherited_files_identical=True,evaluation_and_augmentation_ast_identical=True)
        for n,kind in [(n,k) for n in [7,11,21,66] for k in [CANDIDATE,HARD,CAPACITY]]:
            rng=np.random.default_rng(9);obs=rng.normal(size=(320,n)).astype(np.float32);mask=rng.random(obs.shape)>.2
            mask[100:280,0]=False;obs[~mask]=0;emb,corr=correlation_init(obs[:150],2021)
            changed=obs.copy();changed[240:]=99999;cm=mask.copy();cm[240:]=~cm[240:]
            seed_all();original=ForecastModel(n,'M4_Cluster_Hard' if kind==HARD else 'M4_Cluster_Full',emb,corr,2021)
            original_rng=torch.get_rng_state().clone();seed_all();model=make_model(dict(seed=2021,model=kind),dict(columns=list(range(n)),embedding=emb,corr=corr)).eval()
            equal(original_rng,torch.get_rng_state());assert all(parameter_counts(original)[k]+n*model.collab.k==parameter_counts(model)[k] for k in ['total_relation_parameters','collaborator_parameters','total_model_parameters'])
            for name,v in original.state_dict().items():
                equal(v,model.state_dict()[name].cpu())
            seed_all();second=make_model(dict(seed=2021,model=kind),dict(columns=list(range(n)),embedding=emb,corr=corr)).eval()
            assert state_digest(model.state_dict())==state_digest(second.state_dict())
            aa=args_from(obs,mask,240);bb=args_from(changed,cm,240)
            with torch.no_grad():
                pred=model.predict_causal(*aa)[0];equal(pred,model.predict_causal(*bb)[0])
                batch=[v.repeat(2,1,1) for v in aa];p=model.predict_causal(*batch)[0];batch[0][1]=99999;equal(p[0],model.predict_causal(*batch)[0][0])
                fixed=model.collab(*aa)[0];equal(fixed[aa[1]],aa[0][aa[1]])
                aa[1][:,48,0]=False;a=model.collab(*aa);aa[0][:,48,0]=12345;b=model.collab(*aa)
                for j in [2,4]:torch.testing.assert_close(a[j][:,48,0],b[j][:,48,0],rtol=0,atol=1e-6)
            original=original.cuda().eval()
            aa=args_from(obs,mask,240)
            coordinate=model.collab.loading_q.detach().clone()
            with torch.no_grad():
                original_out=original.collab(*aa)
                model.collab.loading_q.zero_()
                zero=model.collab(*aa)
                for x,y in zip(original_out,zero):torch.testing.assert_close(x,y,rtol=2e-5,atol=2e-5)
                model.collab.loading_q.copy_(coordinate)
                normal=model.collab(*aa);equal(normal[3],original_out[3])
                empty=[v.clone() for v in aa];empty[1].zero_()
                assert all(torch.isfinite(v).all() for v in model.collab(*empty))
            saved_p=model.collab.P.detach().clone()
            if kind==HARD:
                # Controlled multi-peer hard cluster; singleton clusters correctly have no loading update.
                with torch.no_grad():model.collab.P.copy_(model.collab.P[0:1].expand_as(model.collab.P))
            loss=model.collab(*aa)[1].square().mean()
            grad=torch.autograd.grad(loss,model.collab.loading_q)[0]
            assert torch.isfinite(grad).all() and grad.abs().sum()>0
            with torch.no_grad():model.collab.P.copy_(saved_p)
            if kind==HARD:
                u=model.collab.memberships();assert ((u.detach()>0).sum(-1)==1).all()
                ste_loss=(u*torch.arange(model.collab.k,device='cuda')).sum()
                eg,pg=torch.autograd.grad(ste_loss,(model.collab.E,model.collab.P))
                assert eg.abs().sum()>0 and pg.abs().sum()>0
            for p in model.base.parameters():p.requires_grad_(False)
            model.train();model.base.eval();before=state_digest(model.base.state_dict());optimizer=torch.optim.Adam(model.collab.parameters(),lr=.002)
            loss=model.collab(*bb)[1].square().mean()+.05*model.collab.structure_loss();optimizer.zero_grad();loss.backward();optimizer.step()
            assert state_digest(model.base.state_dict())==before
            result['synthetic'].append(dict(n=n,model=kind,future_byte_error=0,cross_origin_byte_error=0,observed_identity=True,leave_one_out=True,
                frozen_stage1=True,initial_trainable_states_equal=True,coordinate_degeneracy_and_gradients=True,confidence_unchanged=True,added_NK_parameters=True,reproducible=True))
            del original,model,second,optimizer,loss,a,b,fixed,pred,p;torch.cuda.empty_cache();print('GATE',n,flush=True)
        for n in [7,11,21,66]:
            emb,corr=correlation_init(np.random.default_rng(3).normal(size=(200,n)),2021)
            seed_all();soft=make_model(dict(seed=2021,model=CANDIDATE),dict(columns=list(range(n)),embedding=emb,corr=corr))
            seed_all();cap=make_model(dict(seed=2021,model=CAPACITY),dict(columns=list(range(n)),embedding=emb,corr=corr))
            assert parameter_counts(soft)==parameter_counts(cap)
            assert state_digest(soft.state_dict())==state_digest(cap.state_dict())
            del soft,cap;torch.cuda.empty_cache()
        # Real initialization checks use only cached training correlation/embedding, not outcomes.
        for job in tasks.values():
            name=f"{job['dataset']}__{job['scenario']}__seed{job['seed']}"
            cache=BASE/'data_cache'/f'{name}.pt';meta=json.loads(cache.with_suffix('.json').read_text(encoding='utf-8'));assert digest(cache)==meta['cache_sha256']
            data=torch.load(cache,map_location='cpu',weights_only=False);seed_all(job['seed']);model=make_model(job,data)
            m1tag=key(job['dataset'],job['scenario'],job['seed'],'M1_Ch3_Clip');cp=BASE/'runs/cache'/f'{m1tag}.pt'
            tr=json.loads((BASE/'runs/registry'/f'{m1tag}.train.json').read_text(encoding='utf-8'));assert digest(cp)==tr['checkpoint_sha256']
            result['real_initialization'].append(dict(key=job['key'],cache_sha256=digest(cache),warmstart_sha256=digest(cp),
                initial_trainable_states_equal=model.initialization_audit['all_trainable_state_equal'],rng_unchanged=model.initialization_audit['rng_unchanged']))
            del model,data;torch.cuda.empty_cache()
        emb,corr=correlation_init(np.random.default_rng(2).normal(size=(200,66)),2021)
        for kind in [CANDIDATE,HARD,CAPACITY]:
            model=make_model(dict(seed=2021,model=kind),dict(columns=list(range(66)),embedding=emb,corr=corr)).train()
            x=torch.randn(32,96,66,device='cuda');m=torch.rand_like(x)>.3;args=[x,m,torch.ones_like(x)*24,torch.zeros_like(x),torch.ones_like(x)]
            torch.cuda.reset_peak_memory_stats();opt=torch.optim.Adam(model.parameters());out=model(*args)
            loss=out[0].abs().mean()+out[3].mean()+out[4].abs().mean()+.05*model.collab.structure_loss();loss.backward();opt.step();torch.cuda.synchronize()
        result.update(all_passed=True,peak_memory_mb=torch.cuda.max_memory_allocated()/1024**2,train_keys=25,diagnostic_keys=17)
    except Exception:result['error']=traceback.format_exc();raise
    finally:result['elapsed_seconds']=time.time()-start;write_json(HERE/'gate_results.json',result)

if __name__=='__main__':main()
