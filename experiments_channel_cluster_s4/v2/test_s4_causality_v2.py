"""Synthetic/validation-only gates; never reads scored test labels."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import json
import numpy as np
import torch
from channel_cluster_collab import MODELS,ForecastModel,SEED,correlation_init
from protocol import causal_stream,prefix_input

def byte_equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))

def model_gate(model,*args):
    model.eval()
    with torch.no_grad():
        first=model(*args); second=model(*[v.clone() for v in args])
        byte_equal(first[0],second[0]);byte_equal(first[5],second[5])
        error=0.;zerror=0.
        if model.collab:
            changed=[v.clone() for v in args];x,m=changed[:2];i=0;tau=48
            m[:,tau,i]=False
            raw=model.collab(*changed)
            x[:,tau,i]=12345.
            raw2=model.collab(*changed)
            error=(raw[2][:,tau,i]-raw2[2][:,tau,i]).abs().max().item()
            zerror=(raw[4][:,tau,i]-raw2[4][:,tau,i]).abs().max().item()
            assert error<=1e-6 and zerror<=1e-6,(error,zerror)
            assert torch.equal(raw2[0][m],x[m])
    return dict(repeat_prediction_max_error=0.,loo_max_error=error,loo_raw_z_max_error=zerror,observed_fidelity=True)

def future_gate(models,obs,mask,t,device):
    changed=obs.copy();changed_mask=mask.copy()
    changed[t:]=99999.;changed_mask[t:]=~changed_mask[t:]
    a=causal_stream(obs,mask);b=causal_stream(changed,changed_mask)
    for u,v in zip(a,b):assert u[:t].tobytes()==v[:t].tobytes()
    result={}
    for kind,model in models.items():
        args=[torch.tensor(v[None],device=device) for v in prefix_input(obs,mask,t,kind)]
        args2=[torch.tensor(v[None],device=device) for v in prefix_input(changed,changed_mask,t,kind)]
        for u,v in zip(args,args2):byte_equal(u,v)
        with torch.no_grad():
            p=model.predict_causal(*args);q=model.predict_causal(*args2)
        byte_equal(p[0],q[0]);byte_equal(p[5],q[5])
        result[kind]=dict(input_max_error=0.,forecast_max_error=0.,**model_gate(model,*args))
    return result

def batch_isolation_gate(models,obs,mask,t,device):
    result={}
    for kind,model in models.items():
        args=[torch.tensor(v[None],device=device).repeat(3,1,1) for v in prefix_input(obs,mask,t,kind)]
        changed=[v.clone() for v in args]
        changed[0][1:]=99999.;changed[1][1:]=~changed[1][1:]
        changed[3][1:]=-99999.;changed[4][1:]=99999.
        with torch.no_grad():a=model.predict_causal(*args);b=model.predict_causal(*changed)
        byte_equal(a[0][0],b[0][0]);byte_equal(a[5][0],b[5][0])
        result[kind]=dict(other_origins_max_error=0.,byte_equal=True)
    return result

def main():
    torch.set_num_threads(4);torch.manual_seed(SEED)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    rng=np.random.default_rng(SEED);out={};checks=0
    assert torch.cuda.is_available(),'CPU and CUDA gates are both mandatory'
    for device in ('cpu','cuda'):
        out[device]={}
        for n in (7,11,21):
            obs=rng.normal(size=(360,n)).astype(np.float32);mask=rng.random(obs.shape)>.3
            mask[110:280,0]=False;obs[~mask]=0
            embedding,corr=correlation_init(obs[:180]);models={}
            for k in MODELS:
                torch.manual_seed(SEED);models[k]=ForecastModel(n,k,embedding,corr).to(device).eval()
            out[device][str(n)]={str(t):future_gate(models,obs,mask,t,device) for t in (96,179,281)}
            checks+=15
            out[device][str(n)]['batch_isolation']=batch_isolation_gate(models,obs,mask,281,device)
            del models
    from run_experiment import augment
    for device in ('cpu','cuda'):
        np.random.seed(SEED)
        x=torch.arange(96,device=device).float()[None,:,None].repeat(64,1,7)
        m=torch.ones_like(x,dtype=torch.bool);m[:,1::2]=False;x[:,1::2]=x[:,::2]
        mu=x+10;scale=x+1;boundary=torch.full((64,1,7),-7.,device=device)
        boundary_gap=torch.zeros_like(boundary);bmu=boundary-10;bscale=boundary.abs()
        xx,mm,gg,uu,ss=augment(x,m,torch.zeros_like(x),mu,scale,boundary,boundary_gap,bmu,bscale,.5)
        idx=torch.where(mm,torch.arange(96,device=device)[None,:,None]+1,0).cummax(1).values
        affected=(m & ~mm).any(1,keepdim=True).expand_as(m);hidden=affected & ~mm
        for actual,original,bound in [(xx,x,boundary),(uu,mu,bmu),(ss,scale,bscale)]:
            expected=torch.cat([bound,original],1).gather(1,idx)
            assert torch.equal(actual[hidden],expected[hidden])
        assert torch.equal(xx[mm],x[mm])
    raw=np.arange(400,dtype=np.float32)[:,None];mask=np.ones_like(raw,dtype=bool)
    mask[130:]=False;raw[~mask]=0
    streams=causal_stream(raw,mask)
    assert np.all(streams[0][200:296]==129)
    for s in streams[5:]:assert np.array_equal(s[130:],np.repeat(s[129:130],270,axis=0))
    # Independent scalar oracle, including warmup, last-192 count, zero variance floor.
    obs=rng.normal(size=(420,3)).astype(np.float32);mask=rng.random(obs.shape)>.2
    streams=causal_stream(obs,mask)
    for j in range(3):
        history=[]
        for s in range(len(obs)):
            if streams[2][s,j]:history.append(float(streams[1][s,j]))
            recent=np.asarray(history[-192:],dtype=np.float32)
            mu=float(np.median(recent)) if len(history)>=8 else float(recent.mean()) if len(history) else 0.
            scale=max(.5*1.4826*np.median(np.abs(recent-mu))+.5*np.std(recent),.03) if len(history)>=8 else 1.
            assert abs(streams[5][s,j]-mu)<1e-6 and abs(streams[6][s,j]-scale)<1e-6
    zeros=causal_stream(np.zeros((20,1),np.float32),np.ones((20,1),bool))
    assert zeros[6][-1,0]==np.float32(.03)
    out.update(checks=checks,all_passed=True,augmentation_cpu_cuda=True,scalar_slow_oracle=True,stream_boundary=True)
    print('PASS: 90 CPU/CUDA bytewise future gates, LOO raw/raw_z, fidelity, cross-origin isolation, slow statistics, augmentation',flush=True)
    return out

if __name__=='__main__':main()
