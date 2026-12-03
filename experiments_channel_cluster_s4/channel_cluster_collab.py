"""Independent S4 implementation. Never imports or changes historical experiments."""
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'code'/'DUET'))
from ts_benchmark.baselines.duet.models.duet_model import DUETModel
L = H = 96
SEED = 2021
MODELS = ['B0','B1','S3_Base','S4_Dense_NoCluster','S4_Cluster_Full']

def correlation_init(train):
    """Pairwise finite training observations only; no imputed/test correlations."""
    n = train.shape[1]
    c = np.eye(n)
    for i in range(n):
        for j in range(i):
            ok = np.isfinite(train[:,i]) & np.isfinite(train[:,j])
            v = np.corrcoef(train[ok,i],train[ok,j])[0,1] if ok.sum()>2 else 0
            c[i,j] = c[j,i] = abs(v) if np.isfinite(v) else 0
    u,s,_ = np.linalg.svd(c)
    e = np.zeros((n,32),np.float32)
    e[:,:n] = u*np.sqrt(s)[None,:]
    # Row-orthogonal random completion in remaining dimensions when possible.
    q,_ = np.linalg.qr(np.random.default_rng(SEED).normal(size=(32-n,n)))
    if 32-n >= n:
        e[:,n:] = .01*q.T
    else:
        q,_ = np.linalg.qr(np.random.default_rng(SEED).normal(size=(n,32-n)))
        e[:,n:] = .01*q
    return torch.tensor(e), c

class ChannelCollaborator(nn.Module):
    def __init__(self,n,embedding,dense=False):
        super().__init__()
        self.n=n; self.k={7:4,11:5,21:6}[n]; self.d=16; self.dense=dense
        self.enc=nn.Sequential(nn.Conv1d(n,n*16,5,padding=2,groups=n),nn.GELU(),
                               nn.Conv1d(n*16,n*16,1,groups=n))
        self.dec=nn.Sequential(nn.Conv1d(n*16,n*16,1,groups=n),nn.GELU(),
                               nn.Conv1d(n*16,n,1,groups=n))
        self.a=nn.Parameter(torch.tensor(1.)); self.b=nn.Parameter(torch.tensor(-1.5))
        self.register_buffer('offdiag',~torch.eye(n,dtype=torch.bool))
        if dense:
            self.A=nn.Parameter(torch.zeros(n,n))
        else:
            self.E=nn.Parameter(embedding.clone())
            # Farthest-first deterministic prototypes in training correlation embedding.
            unit=F.normalize(embedding,dim=-1); chosen=[0]
            for _ in range(1,self.k):
                dist=(unit@unit[chosen].T).max(1).values
                dist[chosen]=float('inf'); chosen.append(int(dist.argmin()))
            self.P=nn.Parameter(embedding[chosen].clone())

    def memberships(self):
        score=F.normalize(self.E,dim=-1)@F.normalize(self.P,dim=-1).T
        val,idx=score.topk(2,dim=-1)
        return torch.zeros_like(score).scatter(1,idx,(val/.2).softmax(-1))

    def diversity(self):
        if self.dense:return self.a*0
        u=self.memberships(); gram=u.T@u
        return (gram/gram.norm().clamp_min(1e-8)-torch.eye(self.k,device=u.device)/self.k**.5).square().sum()

    def forward(self,x,m,gap):
        b,l,n=x.shape
        h=self.enc(x.transpose(1,2)).reshape(b,n,16,l).permute(0,3,1,2)
        if self.dense:
            weights=self.A.masked_fill(~self.offdiag,-float('inf')).softmax(-1)
            w=weights[None,None]*m[:,:,None,:]
            den=w.sum(-1); coef=w/(den[...,None]+1e-5)
            conf=den
        else:
            u=self.memberships()
            # [i,j,k] with diagonal zero BEFORE reduction. Algebraically identical
            # to S_num - own, but bitwise independent of own invalid encoding.
            peer=u[None,:,:]*self.offdiag[:,:,None]
            den=torch.einsum('ijk,blj->blik',peer,m.float())
            coef=torch.einsum('ik,ijk,blik->blij',u,peer,1/(den+1e-5))*m[:,:,None,:]
            conf=torch.einsum('ik,blik->bli',u,den).clamp_min(0)
        c=torch.einsum('blij,bljd->blid',coef,h)
        raw=self.dec(c.permute(0,2,3,1).reshape(b,n*16,l)).transpose(1,2)
        ratio=m.float().mean(1,keepdim=True)
        anchor=((x-raw)*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)
        collab=raw+ratio*anchor
        beta=torch.sigmoid(self.a*gap.log1p()+self.b)*conf/(conf+.15)
        fixed=torch.where(m,x,(1-beta)*x+beta*collab)
        return fixed,collab,raw,beta

class Backbone(nn.Module):
    def __init__(self,n,width=512):
        super().__init__()
        cfg=SimpleNamespace(enc_in=n,seq_len=L,pred_len=H,d_model=width,d_ff=width*2,
            hidden_size=128,dropout=.1,fc_dropout=.1,e_layers=2,factor=3,
            output_attention=False,n_heads=8,activation='gelu',CI=True,
            noisy_gating=True,num_experts=4,k=2,moving_avg=25)
        self.net=DUETModel(cfg)
        self.net.Channel_transformer.register_forward_hook(self._feature)
        self.net.linear_head.register_forward_hook(self._pre)
    def _feature(self,module,inputs,out):self.feat=out[0]
    def _pre(self,module,inputs,out):self.pre=out.transpose(1,2)
    def forward(self,x):
        if self.training:y,p=self.net(x)
        else:
            with torch.random.fork_rng(devices=[x.device.index] if x.is_cuda else []):
                torch.manual_seed(SEED); y,p=self.net(x)
        return y,self.feat,self.pre,p

class ForecastModel(nn.Module):
    def __init__(self,n,kind,embedding,width=512):
        super().__init__(); self.kind=kind
        self.base=Backbone(n,width)
        self.collab=ChannelCollaborator(n,embedding,kind=='S4_Dense_NoCluster') if kind.startswith('S4') else None
    def reconstruct(self,x,m,gap):
        if self.collab:return self.collab(x,m,gap)
        return x,None,None,None
    def forward(self,x,m,gap):
        fixed,collab,raw,beta=self.reconstruct(x,m,gap)
        y,f,p,penalty=self.base(fixed)
        return y,f,p,penalty,collab,fixed

    def predict_causal(self,x,m,gap):
        """Isolate forecast origins, including value-dependent sparse GEMM shapes.

        Original DUET sparse dispatch changes expert batch sizes with other
        samples. Even without BatchNorm, CUDA GEMM rounding can then depend on
        future-origin rows. A singleton invocation removes that last dependency.
        Offline training/validation selection keep their fixed minibatch protocol.
        """
        assert not self.training
        parts=[self(x[i:i+1],m[i:i+1],gap[i:i+1]) for i in range(len(x))]
        return tuple(None if values[0] is None else
                     torch.stack(values).mean() if values[0].ndim==0 else torch.cat(values,0)
                     for values in zip(*parts))
