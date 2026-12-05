import os,sys
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';sys.dont_write_bytecode=True
import time,traceback
import numpy as np
import torch
from torch.nn import functional as F
from registry import HERE,write_json,matrix,key
from models import ForecastModel,COLLAB,FFILL,correlation_init,parameter_counts
from ctf_adapter import CTF
from protocol import causal_stream
from data import normalized
from run_experiment import setup,seed_all,augmented

def equal(a,b):
    assert a.dtype==b.dtype and a.shape==b.shape
    assert torch.equal(a.contiguous().reshape(-1).view(torch.uint8),b.contiguous().reshape(-1).view(torch.uint8))
def args_from(obs,mask,t,kind):
    streams=causal_stream(obs,mask)
    x=obs if kind=='ChannelTokenFormer' else streams[0] if kind in FFILL else streams[1]
    return [torch.tensor(v[t-96:t][None],device='cuda') for v in [x,streams[2],streams[4],streams[5],streams[6]]]
def main():
    setup();seed_all();start=time.time();result=dict(all_passed=False,checks=[],memory=[],formula={})
    try:
        assert len(matrix())==58
        models=list(dict.fromkeys(j['model'] for j in matrix().values()))
        for n in [7,11,21,66]:
            rng=np.random.default_rng(2021);obs=rng.normal(size=(320,n)).astype(np.float32);mask=rng.random(obs.shape)>.2
            mask[100:280,0]=False;obs[~mask]=0
            emb,corr=correlation_init(obs[:150]);changed=obs.copy();changed[240:]=99999
            cm=mask.copy();cm[240:]=~cm[240:]
            a=causal_stream(obs,mask);b=causal_stream(changed,cm)
            for x,y in zip(a,b):assert x[:240].tobytes()==y[:240].tobytes()
            for kind in models:
                seed_all();model=(CTF(n,32) if kind=='ChannelTokenFormer' else ForecastModel(n,kind,emb,corr)).cuda().eval()
                aa=args_from(obs,mask,240,kind);bb=args_from(changed,cm,240,kind)
                with torch.no_grad():
                    pred=model.predict_causal(*aa)[0];equal(pred,model.predict_causal(*bb)[0]);assert pred.shape==(1,96,n) and pred.isfinite().all()
                    batch=[v.repeat(2,1,1) for v in aa];pa=model.predict_causal(*batch)[0]
                    batch[0][1]=99999;pb=model.predict_causal(*batch)[0];equal(pa[0],pb[0])
                    if kind=='ChannelTokenFormer':
                        ref=model.reference_single(aa[0],aa[1]);torch.testing.assert_close(pred,ref,rtol=2e-5,atol=2e-5)
                        xx=aa[0].repeat(2,1,1);mm=aa[1].repeat(2,1,1);mm[1,:,1:]=False
                        yy=model(xx,mm)[0]
                        for i in range(2):torch.testing.assert_close(yy[i:i+1],model.reference_single(xx[i:i+1],mm[i:i+1]),rtol=3e-5,atol=3e-5)
                    if kind in COLLAB and kind!='A0_SlowBase_Only':
                        aa[1][:,48,0]=False;r=model.collab(*aa);aa[0][:,48,0]=12345;s=model.collab(*aa)
                        for j in [2,4]:torch.testing.assert_close(r[j][:,48,0],s[j][:,48,0],rtol=0,atol=1e-6)
                result['checks'].append(dict(n=n,model=kind,future_byte_error=0,cross_origin_byte_error=0))
                del model;torch.cuda.empty_cache()
            print('CAUSAL_GATES',n,flush=True)
            seed_all();full=ForecastModel(n,'S4_Cluster_Full',emb,corr).cuda()
            seed_all();low=ForecastModel(n,'A3_LowRank_PlusConv',emb,corr).cuda()
            assert parameter_counts(full)==parameter_counts(low)
            for (ka,pa),(kb,pb) in zip(full.named_parameters(),low.named_parameters()):assert ka==kb;equal(pa,pb)
            torch.testing.assert_close(low.collab.memberships(),low.collab.gamma.sigmoid()[:,None]*(low.collab.E@low.collab.P.T/.2).softmax(-1),rtol=0,atol=0)
            hard=ForecastModel(n,'A4_Cluster_Hard',emb,corr).cuda();u=hard.collab.memberships()
            assert ((u.detach()!=0).sum(-1)==1).all()
            (u*torch.randn_like(u)).sum().backward();assert hard.collab.E.grad.abs().sum()>0 and hard.collab.P.grad.abs().sum()>0
            random_model=ForecastModel(n,'A5_Cluster_Random',emb,corr).cuda()
            assert not random_model.collab.E.requires_grad and not random_model.collab.P.requires_grad
            dense=ForecastModel(n,'A2_Dense_Exact',emb,corr).cuda();c=dense.collab
            x=torch.randn(2,96,n,device='cuda');m=torch.rand_like(x)>.3;gap=torch.ones_like(x)*24;mu=torch.zeros_like(x);scale=torch.ones_like(x)
            capture={}
            h1=c.enc.register_forward_hook(lambda mod,args,out:capture.update(h=out.reshape(2,n,16,96).permute(0,3,1,2)))
            h2=c.dec.register_forward_pre_hook(lambda mod,args:capture.update(c=args[0].reshape(2,n,16,96).permute(0,3,1,2)))
            c(x,m,gap,mu,scale)
            w=c.A.masked_fill(~c.offdiag,-float('inf')).softmax(-1)*c.gamma.sigmoid()[:,None]
            w=w[None,None]*m[:,:,None,:];expected=torch.einsum('blij,bljd->blid',w/(w.sum(-1)[...,None]+1e-5),capture['h'])
            torch.testing.assert_close(capture['c'],expected,rtol=0,atol=1e-6);h1.remove();h2.remove()
            slow=ForecastModel(n,'A0_SlowBase_Only',emb,corr).cuda();one=slow.collab(x,m,gap,mu,scale)[0]
            xx=x.clone();xx[:,:,1:]=99999;two=slow.collab(xx,m,gap,mu,scale)[0];equal(one[:,:,0],two[:,:,0])
            result['formula'][str(n)]=dict(exact_capacity=parameter_counts(full),ste_gradients=True,dense_exact=True,slow_no_peers=True,random_frozen=True)
            del full,low,hard,random_model,dense,slow;torch.cuda.empty_cache()
        # Train-only sufficient statistics must not depend on later values.
        raw=np.random.default_rng(4).normal(size=(300,11)).astype(np.float32);alt=raw.copy();alt[210:]=99999
        x=normalized(raw,210);y=normalized(alt,210)
        for i in [1,2,4]:np.testing.assert_array_equal(x[i],y[i])
        equal(x[3],y[3])
        # Augmentation RNG isolation and full training batch memory for each architecture.
        emb,corr=correlation_init(raw[:200]);d={k:torch.randn(400,11,device='cuda') for k in ['repair','gap','slow_mu','slow_scale']}
        origins=torch.tensor([150,200],device='cuda');args=[torch.randn(2,96,11,device='cuda'),torch.ones(2,96,11,dtype=torch.bool,device='cuda'),torch.ones(2,96,11,device='cuda'),torch.zeros(2,96,11,device='cuda'),torch.ones(2,96,11,device='cuda')]
        aa=augmented(args,d,origins,1,2);np.random.rand(100);torch.rand(100,device='cuda');bb=augmented(args,d,origins,1,2)
        for a,b in zip(aa,bb):equal(a,b)
        emb,corr=correlation_init(np.random.default_rng(5).normal(size=(220,66)))
        for kind in ['S3_Base','B2_DUET_MaskAug']+COLLAB+['ChannelTokenFormer']:
            model=(CTF(66,32) if kind=='ChannelTokenFormer' else ForecastModel(66,kind,emb,corr)).cuda().train()
            x=torch.randn(32,96,66,device='cuda');m=torch.rand_like(x)>.3;args=[x,m,torch.ones_like(x)*24,torch.zeros_like(x),torch.ones_like(x)]
            opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad]);torch.cuda.reset_peak_memory_stats()
            out=model(*args);loss=out[0].abs().mean()+out[3].mean()
            if model.collab:loss=loss+out[4].abs().mean()+.05*model.collab.structure_loss()
            loss.backward();opt.step();torch.cuda.synchronize()
            result['memory'].append(dict(model=kind,peak_memory_mb=torch.cuda.max_memory_allocated()/1024**2));print('MEMORY_GATE',kind,result['memory'][-1],flush=True)
            del model,opt,out,loss,x,m,args;torch.cuda.empty_cache()
        from data import cross_ridge
        synthetic=np.random.default_rng(77).normal(size=(500,7)).astype(np.float32)
        em=np.random.default_rng(78).random(synthetic.shape)>.2
        dd=dict(clean=synthetic,eff=em,repair=synthetic.copy(),ffill=synthetic.copy(),train_end=350,columns=list(range(7)))
        rr,fit=cross_ridge(dd)
        dd2={k:(v.copy() if isinstance(v,np.ndarray) else v) for k,v in dd.items()}
        for k in ['clean','repair','ffill']:dd2[k][400:]=99999
        dd2['eff'][400:]=~dd2['eff'][400:]
        ss,fit2=cross_ridge(dd2)
        assert fit==fit2 and rr[:400].tobytes()==ss[:400].tobytes()
        from report import physical_draws,weighted_station_margin,station_components
        u=np.random.default_rng(2).random((66,11));v=np.random.default_rng(3).random((66,11))
        draws,invalid=physical_draws(u,v,seed=2021,reps=2000)
        assert np.isfinite(draws).all() and len(draws)==2000
        assert np.isnan(weighted_station_margin(station_components(u),np.array([6,0,0,0,0,0])))
        # Repeated original station IDs never create within-station edges.
        components=station_components(u);components[np.diag_indices(6)]=1e99
        value=weighted_station_margin(components,np.array([3,3,0,0,0,0]))
        assert np.isclose(value,(components[0,1]+components[1,0])/2)
        result['physical_bootstrap']=dict(invalid_redraws=invalid,finite=True)
        result['all_passed']=True
    except Exception:
        result['error']=traceback.format_exc();raise
    finally:
        result['elapsed_seconds']=time.time()-start;write_json(HERE/'gate_results.json',result)
if __name__=='__main__':main()
