"""Mandatory synthetic-only gates. No real test windows or test labels are read."""
import os,sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
import json,time,traceback
from pathlib import Path
import numpy as np
import torch
from models import MODELS,ForecastModel,ChannelCollaborator,correlation_init
from external_models import EXTERNAL,ExternalModel
from protocol import causal_stream
HERE=Path(__file__).resolve().parent

def setup():
    torch.set_num_threads(4);torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(2021)

def equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
    return 0.

def args_from(obs,mask,t,kind,device):
    ff,rep,eff,_,gap,mu,scale=causal_stream(obs[:t],mask[:t])
    vals=[ff if kind in EXTERNAL+['DUET_ffill'] else rep,eff,gap,mu,scale]
    return [torch.tensor(v[-96:][None],device=device) for v in vals]

def formula_gate(n,device):
    rng=np.random.default_rng(79);emb,corr=correlation_init(rng.normal(size=(150,n)),2021)
    assert emb.shape==(n,32)
    u,s,_=np.linalg.svd(corr);k=min(n,32)
    np.testing.assert_array_equal(emb.numpy()[:,:k],(u[:,:k]*np.sqrt(s[:k])[None,:]).astype(np.float32))
    x=torch.randn(2,96,n,device=device);m=torch.rand_like(x)>.3;gap=torch.ones_like(x)*12;mu=torch.zeros_like(x);scale=torch.ones_like(x)
    result={}
    for kind in MODELS[2:]:
        module=ChannelCollaborator(n,emb,corr,kind).to(device).eval()
        captured={}
        def enc_hook(mod,args,out):captured['h']=out.reshape(2,n,16,96).permute(0,3,1,2)
        def dec_hook(mod,args):captured['c']=args[0].reshape(2,n,16,96).permute(0,3,1,2)
        h1=module.enc.register_forward_hook(enc_hook);h2=module.dec.register_forward_pre_hook(dec_hook)
        with torch.no_grad():
            module(x,m,gap,mu,scale);h=captured['h'];actual=captured['c'];off=~torch.eye(n,dtype=torch.bool,device=device)
            if kind=='S4_LinearLOO_NoCluster':
                weights=module.W_lin*off;expected=torch.einsum('ij,blj,bljd->blid',weights,m.float(),h)/max(n-1,1)
                assert not hasattr(module,'gamma') and module.structure_loss()==0
            elif kind in ('S4_Dense_NoGate','S4_Dense_Gated'):
                weights=module.A.masked_fill(~off,-float('inf')).softmax(-1)
                if kind.endswith('Gated'):
                    gates=module.gamma.sigmoid();weights=weights*gates[:,None]*gates[None,:]
                else:assert not hasattr(module,'gamma')
                w=weights[None,None]*m[:,:,None,:].float();den=w.sum(-1)
                expected=torch.einsum('blij,bljd->blid',w/(den[...,None]+1e-5),h)
                assert module.structure_loss()==0
            else:
                assert module.k=={7:5,11:6,21:7,66:11}[n] and module.top_m==(2 if n<=21 else 3)
                score=torch.nn.functional.normalize(module.E,dim=-1)@torch.nn.functional.normalize(module.P,dim=-1).T
                val,idx=score.topk(module.top_m,dim=-1)
                prob=torch.zeros_like(score).scatter(1,idx,(val/.2).softmax(-1));u=module.gamma.sigmoid()[:,None]*prob
                torch.testing.assert_close(module.memberships(),u,rtol=0,atol=0)
                peer=u[None]*off[:,:,None];den=torch.einsum('ijk,blj->blik',peer,m.float())
                z=torch.einsum('ijk,blj,bljd->blikd',peer,m.float(),h)/(den[...,None]+1e-5)
                zz=z.permute(0,2,3,4,1).reshape(2*n,module.k*16,96)
                zz=zz+module.temporal_out(torch.nn.functional.gelu(module.temporal_short(zz)+module.temporal_long(zz)))
                zref=zz.reshape(2,n,module.k,16,96).permute(0,4,1,2,3)
                expected=torch.einsum('ik,blikd->blid',u,zref)
                torch.testing.assert_close(module.structure_loss(),((u@u.T-module.S_prior)[off]).square().mean(),rtol=0,atol=0)
            err=float((actual-expected).abs().max());assert err<=1e-6,(kind,err)
            result[kind]=err
        h1.remove();h2.remove()
    return result

def main():
    setup();assert torch.cuda.is_available()
    result=dict(all_passed=False,algorithm_specification_compliance=False,model_classes=10,checks=[],formula_checks={},memory_checks=[])
    start=time.perf_counter()
    try:
        for n in (7,11,21,66):result['formula_checks'][str(n)]=formula_gate(n,'cuda')
        # All 10 classes, all required N; long-horizon shape coverage on all classes.
        for n,horizon in [(7,96),(11,96),(21,96),(66,96),(7,192),(11,336),(66,192),(66,336)]:
            rng=np.random.default_rng(2021);obs=rng.normal(size=(310,n)).astype(np.float32);mask=rng.random(obs.shape)>.25;mask[100:280,0]=False
            obs[~mask]=0;changed=obs.copy();changed[240:]=99999.;changed_mask=mask.copy();changed_mask[240:]=~changed_mask[240:]
            streams=causal_stream(obs,mask);alt=causal_stream(changed,changed_mask)
            for a,b in zip(streams,alt):assert a[:240].tobytes()==b[:240].tobytes()
            emb,corr=correlation_init(obs[:150],2021)
            for kind in EXTERNAL+MODELS:
                torch.manual_seed(2021)
                model=(ExternalModel(kind,n,horizon) if kind in EXTERNAL else ForecastModel(n,kind,emb,corr,horizon,2021)).cuda().eval()
                args=args_from(obs,mask,240,kind,'cuda');other=args_from(changed,changed_mask,240,kind,'cuda')
                for a,b in zip(args,other):equal(a,b)
                with torch.no_grad():
                    p=model.predict_causal(*args)[0];q=model.predict_causal(*other)[0];equal(p,q)
                    assert p.shape==(1,horizon,n) and p.isfinite().all()
                    row=dict(n=n,H=horizon,model=kind,future_99999_byte_error=0.,loo_error=None,batch_singleton_error=None)
                    if model.collab is not None:
                        a=[x.clone() for x in args];a[1][:,48,0]=False
                        r=model.collab(*a);a[0][:,48,0]=12345.;s=model.collab(*a)
                        err=max(float((r[i][:,48,0]-s[i][:,48,0]).abs().max()) for i in (2,4))
                        assert err<=1e-6,(kind,err);row['loo_error']=err
                    if kind in EXTERNAL:
                        # Distinct samples ensure this is not a repeated-row triviality.
                        batch=args[0].repeat(4,1,1);batch[1]+=1.3;batch[2]*=.2;batch[3]-=.8
                        y=model(batch)[0];z=torch.cat([model(batch[i:i+1])[0] for i in range(4)])
                        err=float((y-z).abs().max());assert err<1e-5,(kind,n,horizon,err)
                        row['batch_singleton_error']=err
                    else:
                        batch=[v.repeat(2,1,1) for v in args];pa=model.predict_causal(*batch)[0]
                        batch[0][1:]=99999.;pb=model.predict_causal(*batch)[0];equal(pa[0],pb[0])
                        row['cross_origin_byte_error']=0.
                    result['checks'].append(row)
                del model,p,q;torch.cuda.empty_cache()
            print('GATES shapes/future/isolation',n,horizon,flush=True)
        # Full training batch memory smoke, actual backward/Adam state at N=66.
        for kind in MODELS:
            emb,corr=correlation_init(np.random.default_rng(5).normal(size=(200,66)),2021)
            model=ForecastModel(66,kind,emb,corr,96,2021).cuda().train()
            x=torch.randn(32,96,66,device='cuda');m=torch.rand_like(x)>.3;args=[x,m,torch.ones_like(x)*24,torch.zeros_like(x),torch.ones_like(x)]
            opt=torch.optim.Adam(model.parameters(),lr=.001);torch.cuda.reset_peak_memory_stats()
            out=model(*args);loss=out[0].abs().mean()+out[3].mean()
            if model.collab:loss=loss+out[4].abs().mean()+.05*model.collab.structure_loss()
            loss.backward();opt.step();torch.cuda.synchronize()
            result['memory_checks'].append(dict(model=kind,N=66,H=96,B=32,peak_allocated_bytes=torch.cuda.max_memory_allocated()))
            del model,opt,out,loss,x,m,args;torch.cuda.empty_cache()
        # Prefix preprocessing oracle including frozen slow stats during total outage.
        obs=np.arange(400,dtype=np.float32)[:,None];mask=np.ones_like(obs,bool);mask[130:]=False;obs[~mask]=0
        streams=causal_stream(obs,mask)
        assert (streams[0][200:296]==129).all()
        for v in streams[5:]:assert np.array_equal(v[130:],np.repeat(v[129:130],270,axis=0))
        result.update(all_passed=True,algorithm_specification_compliance=True)
    except Exception:
        result['failure']=traceback.format_exc();raise
    finally:
        result['elapsed_seconds']=time.perf_counter()-start
        (HERE/'gate_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result

if __name__=='__main__':main()
