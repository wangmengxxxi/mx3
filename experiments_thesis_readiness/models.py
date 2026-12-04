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
MODELS = ['DUET_ffill','S3_Base','S4_LinearLOO_NoCluster','S4_Dense_NoGate','S4_Dense_Gated','S4_Cluster_Full']

def correlation_init(train, seed=2021):
    n=train.shape[1];c=np.eye(n)
    for i in range(n):
        for j in range(i):
            ok=np.isfinite(train[:,i]) & np.isfinite(train[:,j])
            v=np.corrcoef(train[ok,i],train[ok,j])[0,1] if ok.sum()>2 else 0
            c[i,j]=c[j,i]=abs(v) if np.isfinite(v) else 0
    u,s,_=np.linalg.svd(c);k_svd=min(n,32)
    e=np.zeros((n,32),np.float32)
    e[:,:k_svd]=u[:,:k_svd]*np.sqrt(s[:k_svd])[None,:]
    if k_svd<32:
        rng=np.random.default_rng(seed);remaining=32-k_svd
        if remaining>=n:
            q,_=np.linalg.qr(rng.normal(size=(remaining,n)));e[:,k_svd:]=.01*q.T
        else:
            q,_=np.linalg.qr(rng.normal(size=(n,remaining)));e[:,k_svd:]=.01*q
    return torch.tensor(e),c

class ChannelCollaborator(nn.Module):
    def __init__(self,n,embedding,corr,kind):
        super().__init__()
        self.n=n; self.k=min(n,max(4,int(np.ceil(np.sqrt(n)))+2)); self.d=16; self.kind=kind; self.top_m=2 if n<=21 else 3
        self.enc=nn.Sequential(nn.Conv1d(2*n,n*16,5,padding=2,groups=n),nn.GELU(),
                               nn.Conv1d(n*16,n*16,1,groups=n))
        self.dec=nn.Sequential(nn.Conv1d(n*16,n*16,1,groups=n),nn.GELU(),
                               nn.Conv1d(n*16,n,1,groups=n))
        nn.init.normal_(self.dec[-1].weight,std=1e-3); nn.init.zeros_(self.dec[-1].bias)
        self.a=nn.Parameter(torch.tensor(1.2)); self.b=nn.Parameter(torch.tensor(-2.2))
        self.tau_raw=nn.Parameter(torch.full((1,1,n),float(np.log(np.expm1(40.)))))
        self.register_buffer('offdiag',~torch.eye(n,dtype=torch.bool))
        corr=torch.as_tensor(corr,dtype=torch.float32)
        rmax=corr.masked_fill(~self.offdiag,0).max(1).values
        if kind in ('S4_Dense_Gated','S4_Cluster_Full'):
            self.gamma=nn.Parameter(torch.logit(((rmax-.15)/.75).clamp(.02,.95)))
        self.register_buffer('S_prior',(corr-.25).clamp_min(0))
        if kind=='S4_LinearLOO_NoCluster':
            self.W_lin=nn.Parameter(torch.randn(n,n)/np.sqrt(max(n-1,1)))
        elif kind in ('S4_Dense_NoGate','S4_Dense_Gated'):
            self.A=nn.Parameter(torch.zeros(n,n))
        else:
            self.E=nn.Parameter(embedding.clone())
            # Farthest-first deterministic prototypes in training correlation embedding.
            unit=F.normalize(embedding,dim=-1); chosen=[0]
            for _ in range(1,self.k):
                dist=(unit@unit[chosen].T).max(1).values
                dist[chosen]=float('inf'); chosen.append(int(dist.argmin()))
            self.P=nn.Parameter(embedding[chosen].clone())
            self.temporal_short=nn.Conv1d(self.k*self.d,self.k*self.d,3,padding=1,groups=self.k)
            self.temporal_long=nn.Conv1d(self.k*self.d,self.k*self.d,5,padding=6,dilation=3,groups=self.k)
            self.temporal_out=nn.Conv1d(self.k*self.d,self.k*self.d,1,groups=self.k)

    def memberships(self):
        score=F.normalize(self.E,dim=-1)@F.normalize(self.P,dim=-1).T
        val,idx=score.topk(self.top_m,dim=-1)
        prob=torch.zeros_like(score).scatter(1,idx,(val/.2).softmax(-1))
        return self.gamma.sigmoid()[:,None]*prob

    def structure_loss(self):
        if self.kind!='S4_Cluster_Full':return self.a*0
        u=self.memberships()
        return ((u@u.T-self.S_prior)[self.offdiag]).square().mean()

    def forward(self,x,m,gap,slow_mu,slow_scale):
        b,l,n=x.shape
        decay=torch.exp(-gap/(F.softplus(self.tau_raw)+8.))
        x_base=torch.where(m,x,decay*x+(1-decay)*slow_mu)
        z_in=((x_base-slow_mu)/slow_scale).clamp(-8,8)
        # Interleave value/mask for each group: [z0,m0,z1,m1,...].
        pair=torch.stack([z_in,m.float()],dim=2).permute(0,3,2,1).reshape(b,2*n,l)
        h=self.enc(pair).reshape(b,n,16,l).permute(0,3,1,2)
        if self.kind=='S4_LinearLOO_NoCluster':
            w=(self.W_lin*self.offdiag)[None,None]*m[:,:,None,:].float()
            c=torch.einsum('blij,bljd->blid',w,h)/max(n-1,1)
            conf=(m.float().sum(-1,keepdim=True)-m.float())/max(n-1,1)
        elif self.kind in ('S4_Dense_NoGate','S4_Dense_Gated'):
            weights=self.A.masked_fill(~self.offdiag,-float('inf')).softmax(-1)
            if self.kind=='S4_Dense_Gated':
                gates=self.gamma.sigmoid()
                weights=weights*gates[:,None]*gates[None,:]
            w=weights[None,None]*m[:,:,None,:]
            den=w.sum(-1); coef=w/(den[...,None]+1e-5)
            conf=den
            c=torch.einsum('blij,bljd->blid',coef,h)
        else:
            u=self.memberships()
            # [i,j,k] with diagonal zero BEFORE reduction. Algebraically identical
            # to S_num - own, but bitwise independent of own invalid encoding.
            peer=u[None,:,:]*self.offdiag[:,:,None]
            den=torch.einsum('ijk,blj->blik',peer,m.float())
            z=torch.einsum('ijk,blj,bljd->blikd',peer,m.float(),h)/(den.unsqueeze(-1)+1e-5)
            zz=z.permute(0,2,3,4,1).reshape(b*n,self.k*self.d,l)
            zz=zz+self.temporal_out(F.gelu(self.temporal_short(zz)+self.temporal_long(zz)))
            z=zz.reshape(b,n,self.k,self.d,l).permute(0,4,1,2,3)
            c=torch.einsum('ik,blikd->blid',u,z)
            conf=torch.einsum('ik,blik->bli',u,den)
        raw_z_unbounded=self.dec(c.permute(0,2,3,1).reshape(b,n*16,l)).transpose(1,2)
        raw_z=3*torch.tanh(raw_z_unbounded/3)
        raw=slow_mu+slow_scale*raw_z
        ratio=m.float().mean(1,keepdim=True)
        anchor=(((x-raw)*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)).clamp(-slow_scale,slow_scale)
        collab=raw+ratio*anchor
        conf_s=F.avg_pool1d(conf.transpose(1,2),5,stride=1,padding=2).transpose(1,2)
        beta=torch.sigmoid(self.a*gap.log1p()+self.b)*conf_s/(conf_s+.15)
        fixed=torch.where(m,x,(1-beta)*x_base+beta*collab)
        return fixed,collab,raw,beta,raw_z

class Backbone(nn.Module):
    def __init__(self,n,horizon,seed,width=512):
        super().__init__()
        self.seed=seed
        cfg=SimpleNamespace(enc_in=n,seq_len=L,pred_len=horizon,d_model=width,d_ff=width*2,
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
                torch.manual_seed(self.seed); y,p=self.net(x)
        return y,self.feat,self.pre,p

class ForecastModel(nn.Module):
    def __init__(self,n,kind,embedding,corr,horizon=96,seed=2021,width=512):
        super().__init__(); self.kind=kind
        self.base=Backbone(n,horizon,seed,width)
        self.collab=ChannelCollaborator(n,embedding,corr,kind) if kind.startswith('S4') else None
    def reconstruct(self,x,m,gap,slow_mu,slow_scale):
        if self.collab:return self.collab(x,m,gap,slow_mu,slow_scale)
        return x,None,None,None,None
    def forward(self,x,m,gap,slow_mu,slow_scale):
        fixed,collab,raw,beta,raw_z=self.reconstruct(x,m,gap,slow_mu,slow_scale)
        y,f,p,penalty=self.base(fixed)
        return y,f,p,penalty,collab,fixed

    def predict_causal(self,x,m,gap,slow_mu,slow_scale):
        """Isolate forecast origins, including value-dependent sparse GEMM shapes.

        Original DUET sparse dispatch changes expert batch sizes with other
        samples. Even without BatchNorm, CUDA GEMM rounding can then depend on
        future-origin rows. A singleton invocation removes that last dependency.
        Offline training/validation selection keep their fixed minibatch protocol.
        """
        assert not self.training
        parts=[self(x[i:i+1],m[i:i+1],gap[i:i+1],slow_mu[i:i+1],slow_scale[i:i+1]) for i in range(len(x))]
        return tuple(None if values[0] is None else
                     torch.stack(values).mean() if values[0].ndim==0 else torch.cat(values,0)
                     for values in zip(*parts))

