"""Persistent corruptions and strictly prefix-causal preprocessing."""
import hashlib
import numpy as np
import pandas as pd
from models import ROOT,SEED,L,H,correlation_init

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

