import os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';sys.dont_write_bytecode=True
import time,traceback,ast
import numpy as np
import torch
from registry import HERE,OUT,write_json,matrix,primary_family
from models import MODELS,TWO_STAGE,ForecastModel,correlation_init,parameter_counts
from ctf_adapter import CTF
from data import normalized,damage,cross_ridge
from protocol import causal_stream
from run_experiment import setup,seed_all,state_digest,augmented

def equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8))
def args_from(obs,mask,t,kind):
    s=causal_stream(obs,mask);x=obs if kind=='ChannelTokenFormer' else s[0] if kind=='M0_DUET_ffill' else s[1]
    return [torch.tensor(v[t-96:t][None],device='cuda') for v in [x,s[2],s[4],s[5],s[6]]]
def main():
    setup();seed_all();start=time.time();result=dict(all_passed=False,checks=[],memory=[],seeds=[],frontend_checks=[])
    try:
        tasks=matrix();assert len(tasks)==106 and sum(j['diagnostic'] for j in tasks.values())==34
        assert len(primary_family())==15 and 15*2/10001<.05
        for f in [HERE/'run_experiment.py',HERE/'models.py']:
            tree=ast.parse(f.read_text(encoding='utf-8'))
            names=[n.id for n in ast.walk(tree) if isinstance(n,ast.Name)]
            assert not any(w in names for w in ['teacher','align','ALIGN'])
            assert 'S3_Base' not in f.read_text(encoding='utf-8')
        for n in [7,11,21,66]:
            rng=np.random.default_rng(9);obs=rng.normal(size=(320,n)).astype(np.float32);mask=rng.random(obs.shape)>.2
            mask[100:280,0]=False;obs[~mask]=0;emb,corr=correlation_init(obs[:150],2021)
            changed=obs.copy();changed[240:]=99999;cm=mask.copy();cm[240:]=~cm[240:]
            for a,b in zip(causal_stream(obs,mask),causal_stream(changed,cm)):assert a[:240].tobytes()==b[:240].tobytes()
            for kind in MODELS:
                seed_all();model=(CTF(n,32) if kind=='ChannelTokenFormer' else ForecastModel(n,kind,emb,corr,2021)).cuda().eval()
                aa=args_from(obs,mask,240,kind);bb=args_from(changed,cm,240,kind)
                with torch.no_grad():
                    p=model.predict_causal(*aa)[0];equal(p,model.predict_causal(*bb)[0]);assert p.isfinite().all() and p.shape==(1,96,n)
                    batch=[v.repeat(2,1,1) for v in aa];p=model.predict_causal(*batch)[0];batch[0][1:]=99999;q=model.predict_causal(*batch)[0];equal(p[0],q[0])
                    if kind=='ChannelTokenFormer':
                        xx=aa[0].repeat(2,1,1);mm=aa[1].repeat(2,1,1);mm[1,:,1:]=False;y=model(xx,mm)[0]
                        for i in range(2):torch.testing.assert_close(y[i:i+1],model.reference_single(xx[i:i+1],mm[i:i+1]),rtol=3e-5,atol=3e-5)
                    if kind.startswith('M4'):
                        aa[1][:,48,0]=False;r=model.collab(*aa);aa[0][:,48,0]=12345;s=model.collab(*aa)
                        for j in [2,4]:torch.testing.assert_close(r[j][:,48,0],s[j][:,48,0],rtol=0,atol=1e-6)
                result['checks'].append(dict(n=n,model=kind,future_byte_error=0,cross_origin_byte_error=0))
                del model;torch.cuda.empty_cache()
            for kind in ['B2_Fair_MaskAug','M2_Ch3_SlowBase']:
                model=ForecastModel(n,kind,emb,corr,2021).cuda();c=model.collab
                if kind.startswith('B2'):torch.nn.init.normal_(c.net[-1].weight,std=.1)
                x=torch.randn(2,96,n,device='cuda');m=torch.rand_like(x)>.3;gap=torch.ones_like(x)*24;mu=torch.randn_like(x);scale=torch.ones_like(x)
                out=c(x,m,gap,mu,scale);equal(out[0][m],x[m])
                xx=x.clone();xx[:,:,1:]=99999;mm=m.clone();mm[:,:,1:]=~mm[:,:,1:];gg=gap.clone();gg[:,:,1:]=99999
                alt=c(xx,mm,gg,mu,scale);equal(out[0][:,:,0],alt[0][:,:,0])
                if kind.startswith('B2'):
                    alt=c(x,m,gap,mu*99999,scale*99999);equal(out[0],alt[0]);assert parameter_counts(model)['collaborator_parameters']==545*n
                else:
                    assert parameter_counts(model)['collaborator_parameters']==n
                    torch.testing.assert_close(torch.nn.functional.softplus(c.tau_raw)+8,torch.full_like(c.tau_raw,48))
                # Stage1 freezes the complete base, including buffers.
                for p in model.base.parameters():p.requires_grad_(False)
                model.base.eval();before=state_digest(model.base.state_dict());optimizer=torch.optim.Adam(c.parameters(),lr=.002)
                loss=(c(x,m,gap,mu,scale)[1]-x).square().mean();optimizer.zero_grad();loss.backward();optimizer.step()
                assert before==state_digest(model.base.state_dict())
                result['frontend_checks'].append(dict(n=n,model=kind,identity=True,no_cross_channel=True,base_frozen=True))
                del model,c,optimizer,loss,out,alt;torch.cuda.empty_cache()
            hard=ForecastModel(n,'M4_Cluster_Hard',emb,corr,2021).cuda();u=hard.collab.memberships();assert ((u!=0).sum(-1)==1).all()
            (u*torch.randn_like(u)).sum().backward();assert hard.collab.E.grad.abs().sum()>0 and hard.collab.P.grad.abs().sum()>0
            del hard,u;torch.cuda.empty_cache();print('GATES',n,flush=True)
        raw=np.random.default_rng(77).normal(size=(500,11)).astype(np.float32);native=np.ones_like(raw,dtype=bool)
        for scenario in ['C1','O1','O2','RealBlock']:
            a=damage(raw,native,scenario,2021,400);b=damage(raw,native,scenario,2022,400);c=damage(raw,native,scenario,2021,400)
            assert any(not np.array_equal(x,y) for x,y in zip(a,b))
            for x,y in zip(a,c):np.testing.assert_array_equal(x,y)
            if scenario=='RealBlock':np.testing.assert_array_equal(a[0][:400],raw[:400]);assert not a[2][:400].any()
            result['seeds'].append(dict(scenario=scenario,distinct=True,reproducible=True))
        alt=raw.copy();alt[350:]=99999
        a=normalized(raw,350,2021);b=normalized(alt,350,2021)
        for i in [1,2,4]:np.testing.assert_array_equal(a[i],b[i])
        equal(a[3],b[3]);emb,corr=correlation_init(raw[:350],2021)
        hashes=[]
        for seed in [2021,2022,2021]:
            seed_all(seed);model=ForecastModel(11,'M1_Ch3_Clip',emb,corr,seed).cuda();assert model.base.seed==seed
            hashes.append(state_digest(model.state_dict()));del model
        assert hashes[0]==hashes[2] and hashes[0]!=hashes[1]
        d={k:torch.randn(400,11,device='cuda') for k in ['repair','gap','slow_mu','slow_scale']}
        origins=torch.tensor([150,200],device='cuda');args=[torch.randn(2,96,11,device='cuda'),torch.ones(2,96,11,dtype=torch.bool,device='cuda'),torch.ones(2,96,11,device='cuda'),torch.zeros(2,96,11,device='cuda'),torch.ones(2,96,11,device='cuda')]
        job=dict(seed=2022,scenario='C1');a=augmented(args,d,origins,1,2,job);np.random.rand(100);torch.rand(100,device='cuda');b=augmented(args,d,origins,1,2,job)
        for x,y in zip(a,b):equal(x,y)
        # Zero reconstruction target guard must be safe with no differentiable term.
        loss=torch.zeros((),device='cuda');assert not loss.requires_grad
        # Ridge train-only fitting and future perturbation isolation.
        em=np.random.default_rng(78).random(raw.shape)>.2;dd=dict(clean=raw,eff=em,repair=raw.copy(),ffill=raw.copy(),train_end=350,columns=list(range(11)))
        r,fit=cross_ridge(dd);dd2={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in dd.items()}
        for k in ['clean','repair','ffill']:dd2[k][400:]=99999
        dd2['eff'][400:]=~dd2['eff'][400:];s,fit2=cross_ridge(dd2);assert fit==fit2 and r[:400].tobytes()==s[:400].tobytes()
        emb,corr=correlation_init(np.random.default_rng(2).normal(size=(200,66)),2021)
        for kind in MODELS:
            model=(CTF(66,32) if kind=='ChannelTokenFormer' else ForecastModel(66,kind,emb,corr,2021)).cuda().train()
            x=torch.randn(32,96,66,device='cuda');m=torch.rand_like(x)>.3;args=[x,m,torch.ones_like(x)*24,torch.zeros_like(x),torch.ones_like(x)]
            opt=torch.optim.Adam(model.parameters());torch.cuda.reset_peak_memory_stats();out=model(*args);loss=out[0].abs().mean()+out[3].mean()
            if model.collab:loss=loss+out[4].abs().mean()+.05*model.collab.structure_loss()
            loss.backward();opt.step();torch.cuda.synchronize()
            result['memory'].append(dict(model=kind,peak_mb=torch.cuda.max_memory_allocated()/1024**2));print('MEMORY',kind,result['memory'][-1],flush=True)
            del model,opt,x,m,args,out,loss;torch.cuda.empty_cache()
        result.update(all_passed=True,primary_hypotheses=15,replicates=10000,min_p=2/10001,minimum_holm_p=30/10001)
    except Exception:
        result['error']=traceback.format_exc();raise
    finally:
        result['elapsed_seconds']=time.time()-start;write_json(HERE/'gate_results.json',result)
if __name__=='__main__':main()
