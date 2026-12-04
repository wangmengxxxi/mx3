"""Persistent corruptions and strictly prefix-causal preprocessing."""
import hashlib
import numpy as np
import pandas as pd
from channel_cluster_collab import ROOT,SEED,L,H,correlation_init

def causal_stream(obs,mask):
    """Vectorized per-channel raw-valid history. Point s only reads indices <s."""
    t,n=obs.shape
    filled=np.zeros_like(obs); repaired=np.zeros_like(obs)
    spike=np.zeros_like(mask); effective=mask.copy(); gaps=np.zeros_like(obs)
    for j in range(n):
        positions=np.flatnonzero(mask[:,j]);v=obs[positions,j]
        if not len(v):
            gaps[:,j]=np.arange(t)+1;continue
        rank=np.arange(len(v));indices=rank[:,None]-np.arange(48,0,-1)[None,:]
        history=v[np.maximum(indices,0)].copy();history[indices<0]=np.nan
        # Empty warmup rows are excluded, avoiding all-NaN median warnings.
        ready=rank>=8;sp=np.zeros(len(v),bool);clipped=v.copy()
        hist=history[ready]
        if len(hist):
            med=np.nanmedian(hist,1);mad=np.nanmedian(np.abs(hist-med[:,None]),1)
            recent=np.nanmedian(hist[:,-3:],1)
            diff=np.nanmedian(np.abs(hist[:,1:]-hist[:,:-1]),1)
            elapsed=positions[ready]-positions[np.maximum(rank[ready]-1,0)]
            scale_long=np.maximum(1.4826*mad,.05)
            scale_step=np.maximum(1.4826*diff,.05)*np.sqrt(np.minimum(elapsed,9))
            flag=(np.abs(v[ready]-med)>3.5*scale_long)&(np.abs(v[ready]-recent)>3.8*scale_step)
            sp[ready]=flag
            clipped[ready]=np.where(flag,np.clip(v[ready],recent-3*scale_step,recent+3*scale_step),v[ready])
        spike[positions,j]=sp;effective[positions,j]=~sp
        last_rank=np.searchsorted(positions,np.arange(t),side='right')-1
        ok=last_rank>=0
        filled[ok,j]=v[last_rank[ok]];repaired[ok,j]=clipped[last_rank[ok]]
        last=np.maximum.accumulate(np.where(effective[:,j],np.arange(t),-1))
        gaps[:,j]=np.arange(t)-last
    slow_mu=np.zeros_like(obs); slow_scale=np.ones_like(obs)
    for j in range(n):
        positions=np.flatnonzero(effective[:,j])
        if not len(positions):continue
        v=repaired[positions,j]; rank=np.arange(len(v))
        ix=rank[:,None]-np.arange(191,-1,-1)[None,:]
        recent=v[np.maximum(ix,0)].copy();recent[ix<0]=np.nan
        mu=np.nanmean(recent,1); scale=np.ones(len(v),dtype=obs.dtype)
        ready=rank>=7; hist=recent[ready]
        med=np.nanmedian(hist,1)
        mad=1.4826*np.nanmedian(np.abs(hist-med[:,None]),1)
        scale[ready]=np.maximum(.5*mad+.5*np.nanstd(hist,axis=1),.03)
        mu[ready]=med
        last_rank=np.searchsorted(positions,np.arange(t),side='right')-1;ok=last_rank>=0
        slow_mu[ok,j]=mu[last_rank[ok]];slow_scale[ok,j]=scale[last_rank[ok]]
    return filled,repaired,effective,spike,gaps,slow_mu,slow_scale

def load_dataset(name,scenario):
    path=ROOT/'datasets'/'raw_csv'/('AQShunyi_with_real_NaN.csv' if name=='AQShunyi' else name+'.csv')
    df=pd.read_csv(path,encoding_errors='replace'); dates=pd.to_datetime(df.pop('date'))
    assert dates.is_monotonic_increasing and not dates.isna().any()
    raw=df.to_numpy(np.float32); length,n=raw.shape; te=int(length*.7); ve=int(length*.8)
    mean=np.nanmean(raw[:te],0); std=np.maximum(np.nanstd(raw[:te],0),1e-6)
    clean=((raw-mean)/std).astype(np.float32); native=np.isfinite(clean)
    emb,corr=correlation_init(clean[:te])
    rng=np.random.default_rng(SEED); blocked=np.zeros_like(native); durations=[]
    if scenario!='C1':
        lo,hi,rate=(48,144,.22) if scenario=='O1' else (96,240,.28)
        online_mean=((lo+hi)/2)*(1-rate)/rate
        for j in range(n):
            pos=0
            while pos<length:
                pos+=int(rng.geometric(1/online_mean))
                if pos>=length:break
                dur=int(rng.integers(lo,hi+1)); blocked[pos:min(pos+dur,length),j]=True
                durations.append(dur); pos+=dur
    packet=rng.random(clean.shape)<(.30 if scenario=='C1' else .05)
    mask=native & ~blocked & ~packet
    draw=rng.random(clean.shape); prob=.08 if scenario=='C1' else .02
    obs=np.nan_to_num(clean,nan=0.)+4*((draw<prob/2).astype(np.float32)-(draw>=1-prob/2).astype(np.float32))
    obs[~mask]=0
    streams=causal_stream(obs,mask)
    # raw tail outage gap counts masks (not detector mistakes).
    times=np.arange(length)[:,None]; last=np.maximum.accumulate(np.where(mask,times,-1),axis=0)
    maskgap=(times-last).astype(np.float32)
    return dict(clean=clean,obs=obs,mask=mask,ffill=streams[0],repair=streams[1],eff=streams[2],
        spikes=streams[3],gap=streams[4],slow_mu=streams[5],slow_scale=streams[6],maskgap=maskgap,blocked=blocked,embedding=emb,columns=list(df.columns),
        train_end=te,val_end=ve,stride=4 if dates.diff().median()<pd.Timedelta(hours=1) else 2,
        metadata=dict(dataset=name,scenario=scenario,length=length,channels=n,train_end=te,val_end=ve,
            source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),native_missing=int((~native).sum()),
            mean=mean.tolist(),std=std.tolist(),correlation=corr.tolist(),
            block_durations_min=min(durations) if durations else 0,block_durations_max=max(durations) if durations else 0,
            corruption={split:dict(block_rate=float(blocked[a:b].mean()),missing_rate=float((~mask[a:b]).mean()),
                spike_detector_rate=float(streams[3][a:b].mean())) for split,a,b in [('train',0,te),('val',te,ve),('test',ve,length)]}))

def prefix_input(obs,mask,t,kind):
    """Reference audited API never passes a future value to preprocessing."""
    ff,rep,eff,spikes,gap,mu,scale=causal_stream(obs[:t].copy(),mask[:t].copy())
    x=obs[t-L:t].copy() if kind=='B0' else ff[-L:] if kind=='B1' else rep[-L:]
    return x,eff[-L:],gap[-L:],mu[-L:],scale[-L:]
