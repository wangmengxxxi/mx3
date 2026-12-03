"""Future mutation, observed fidelity, no-peer fallback and exact LOO gates."""
import json
from pathlib import Path
import numpy as np
import torch
from channel_cluster_collab import MODELS,ForecastModel,SEED,correlation_init
from protocol import causal_stream,prefix_input

def byte_equal(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype
    assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))

def model_gate(model,x,m,gap):
    model.eval()
    with torch.no_grad():
        first=model(x,m,gap); second=model(x.clone(),m.clone(),gap.clone())
        byte_equal(first[0],second[0]); byte_equal(first[5],second[5])
        if model.collab:
            i=0; tau=48
            x=x.clone(); m=m.clone(); m[:,tau,i]=False
            raw=model.collab(x,m,gap)[2][:,tau,i].clone()
            x[:,tau,i]=12345.
            raw2=model.collab(x,m,gap)[2][:,tau,i]
            error=(raw-raw2).abs().max().item(); assert error<=1e-6,error
            fixed=model.collab(x,m,gap)[0]; assert torch.equal(fixed[m],x[m])
            blank=torch.zeros_like(m)
            assert torch.equal(model.collab(x,blank,gap)[0],x)
        else:error=0.
    return dict(repeat_prediction_max_error=0.,loo_max_error=error,observed_fidelity=True,no_peer_fallback=True)

def future_gate(models,obs,mask,t,device):
    changed=obs.copy(); changed_mask=mask.copy()
    changed[t:]=99999.; changed_mask[t:]=~changed_mask[t:]
    # Full precomputation is also audited, not just the prefix wrapper.
    a=causal_stream(obs,mask); b=causal_stream(changed,changed_mask)
    for u,v in zip(a,b):assert u[:t].tobytes()==v[:t].tobytes()
    result={}
    for kind,model in models.items():
        x,m,g=prefix_input(obs,mask,t,kind); xx,mm,gg=prefix_input(changed,changed_mask,t,kind)
        assert np.array_equal(x,xx) and np.array_equal(m,mm) and np.array_equal(g,gg)
        args=[torch.tensor(v[None],device=device) for v in (x,m,g)]
        args2=[torch.tensor(v[None],device=device) for v in (xx,mm,gg)]
        with torch.no_grad():
            p=model.predict_causal(*args); q=model.predict_causal(*args2)
        byte_equal(p[0],q[0]); byte_equal(p[5],q[5])
        result[kind]=dict(input_max_error=0.,forecast_max_error=0.,**model_gate(model,*args))
    return result

def batch_isolation_gate(models,obs,mask,t,device):
    result={}
    for kind,model in models.items():
        x,m,g=prefix_input(obs,mask,t,kind)
        args=[torch.tensor(v[None],device=device).repeat(8,1,1) for v in (x,m,g)]
        changed=[v.clone() for v in args]
        changed[0][1:]=99999.;changed[1][1:]=~changed[1][1:]
        with torch.no_grad():
            a=model.predict_causal(*args);b=model.predict_causal(*changed)
        byte_equal(a[0][0],b[0][0]);byte_equal(a[5][0],b[5][0])
        result[kind]=dict(other_origins_max_error=0.,byte_equal=True)
    return result

def main():
    torch.set_num_threads(4); torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED); out={}
    for device in ('cpu','cuda'):
        out[device]={}
        for n in (7,11,21):
            obs=rng.normal(size=(360,n)).astype(np.float32); mask=rng.random(obs.shape)>.3
            mask[110:280,0]=False; obs[~mask]=0
            embedding,_=correlation_init(obs[:180]); models={}
            for k in MODELS:
                torch.manual_seed(SEED); models[k]=ForecastModel(n,k,embedding).to(device).eval()
            out[device][str(n)]={str(t):future_gate(models,obs,mask,t,device) for t in (96,179,281)}
            out[device][str(n)]['batch_isolation']=batch_isolation_gate(models,obs,mask,281,device)
            del models
    # Full-window blackouts retain the genuine pre-window stream boundary.
    raw=np.arange(400,dtype=np.float32)[:,None]; mask=np.ones_like(raw,dtype=bool)
    mask[130:]=False; raw[~mask]=0
    ff=causal_stream(raw,mask)[0]
    assert np.all(ff[200:296]==129), 'long outage must not reset to zero at window start'
    from run_experiment import augment
    np.random.seed(SEED)
    x=torch.arange(96).float()[None,:,None].repeat(64,1,7)
    m=torch.ones_like(x,dtype=torch.bool);m[:,1::2]=False
    x[:,1::2]=x[:,::2]
    xx,mm,gg=augment(x,m,torch.zeros_like(x),torch.full((64,1,7),-7.),torch.zeros((64,1,7)))
    assert torch.equal(xx[mm],x[mm])
    idx=torch.where(mm,torch.arange(96)[None,:,None]+1,0).cummax(1).values
    expected=torch.cat([torch.full((64,1,7),-7.),x],1).gather(1,idx)
    assert torch.equal(xx[~mm],expected[~mm]), 'hidden values must not propagate through prefilled missing points'
    out['augmentation_and_stream_boundary']='passed'
    path=Path(__file__).parent/'runs_v1'/'audit'; path.mkdir(parents=True,exist_ok=True)
    (path/'preflight_causality.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print('PASS: 90 CPU/CUDA bytewise future-mutation checks; LOO, fidelity, fallback, augmentation and stream boundary',flush=True)

if __name__=='__main__':main()
