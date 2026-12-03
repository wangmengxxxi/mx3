"""Compact smooth hierarchical calibrators; no clean-label adaptation API."""
import torch
from torch import nn
from torch.nn import functional as F
from core import H,L,repair,descriptor

def smooth_basis():
    t=torch.arange(H,dtype=torch.float64)/H
    raw=torch.stack([torch.ones_like(t),t,torch.cos(2*torch.pi*t),torch.sin(2*torch.pi*t)],1)
    q,_=torch.linalg.qr(raw)
    return q.T.float()

class CompactAdapter(nn.Module):
    def __init__(self,width,n):
        super().__init__()
        self.offset=nn.Parameter(torch.zeros(1,1,n))
        self.scale_delta=nn.Parameter(torch.zeros(1,1,n))
        self.down=nn.Linear(width,4)
        self.up_basis=nn.Linear(4,4,bias=False)
        nn.init.zeros_(self.up_basis.weight)
        self.register_buffer('basis',smooth_basis())

    def forward(self,feat,base,mean):
        wave=(self.up_basis(F.gelu(self.down(feat)))@self.basis).transpose(1,2)
        return self.offset+self.scale_delta*(base-mean)+wave

    def anchor(self):
        # Shrink displacement from initialization, not the random feature projection.
        return sum((p-self.initial[n]).square().sum() for n,p in self.named_parameters())

class Hierarchical(nn.Module):
    def __init__(self,width,n,centers,hierarchical):
        super().__init__()
        self.global_adapter=CompactAdapter(width,n)
        self.clusters=nn.ModuleList([CompactAdapter(width,n) for _ in range(6)] if hierarchical else [])
        self.register_buffer('centers',centers.clone())
        self.initial={}
        for a in [self.global_adapter,*self.clusters]:
            a.initial={name:p.detach().clone() for name,p in a.named_parameters()}

    def route(self,g):
        score,ids=(g@self.centers.T).topk(3,-1)
        return torch.zeros(g.shape[0],6,device=g.device).scatter(1,ids,(score/.15).softmax(-1))

    def forward(self,feat,base,mean,u):
        result=self.global_adapter(feat,base,mean)
        for k,a in enumerate(self.clusters):
            if bool((u[:,k]>0).any()):result=result+u[:,k,None,None]*a(feat,base,mean)
        return result

class OnlineV3:
    def __init__(self,width,n,centers,kind,lr,anchor):
        self.cal=Hierarchical(width,n,centers,kind=='TTA_Cluster_Full').to(centers.device)
        # Initial anchors are ordinary tensors and follow device explicitly.
        for a in [self.cal.global_adapter,*self.cal.clusters]:
            a.initial={name:p.detach().clone() for name,p in a.named_parameters()}
        self.optimizer=torch.optim.Adam(self.cal.parameters(),lr=lr)
        self.kind=kind;self.anchor=anchor;self.updates=0;self.audit=[]

    def update(self,pack):
        base,feat,mean,g,target,revealed,valid,audit=pack
        u=self.cal.route(g)
        mask=revealed if self.kind=='TTA_Naive_K1' else valid
        self.audit.extend(audit)
        if not bool(mask.any()):return
        self.optimizer.zero_grad(set_to_none=True)
        inactive={k:[p.detach().clone() for p in a.parameters()] for k,a in enumerate(self.cal.clusters)
                  if not bool((u[:,k]>0).any())}
        pred=base+self.cal(feat,base,mean,u)
        loss=.5*F.mse_loss(pred[mask],target[mask])+.5*F.smooth_l1_loss(pred[mask],target[mask])
        reg=self.cal.global_adapter.anchor()
        for k,a in enumerate(self.cal.clusters):
            if k not in inactive:reg=reg+3*a.anchor()
        (loss+self.anchor*reg).backward()
        for k in inactive:assert all(p.grad is None for p in self.cal.clusters[k].parameters())
        self.optimizer.step();self.updates+=1
        for k,old in inactive.items():
            assert all(torch.equal(p,q) for p,q in zip(old,self.cal.clusters[k].parameters()))

    @torch.no_grad()
    def predict(self,entry):
        base,feat,mean,g=entry
        u=self.cal.route(g)
        return base+self.cal(feat,base,mean,u),u

@torch.no_grad()
def encode(base,obs,mask,s):
    assert len(obs)==len(mask)==s and s>=L
    x,m=obs[-L:][None],mask[-L:][None]
    fixed,_=repair(x,m)
    y,feat,_,_=base(fixed)
    mean=(fixed*m).sum(1,keepdim=True)/m.sum(1,keepdim=True).clamp_min(1)
    return y.detach(),feat.detach(),mean.detach(),descriptor(fixed,feat).detach()

@torch.no_grad()
def feedback(obs,mask,t,entries):
    assert len(obs)==len(mask)==t
    starts=[t-H-24*i for i in range(6)]+[t-24]
    assert min(starts)>=L
    entries_list=[entries[s] for s in starts]
    base,feat,mean,g=[torch.cat([e[j] for e in entries_list]) for j in range(4)]
    target=torch.zeros_like(base);revealed=torch.zeros_like(base,dtype=torch.bool)
    contexts=torch.zeros(len(starts),L+H,obs.shape[1],device=obs.device)
    masks=torch.zeros_like(contexts,dtype=torch.bool);audit=[]
    for i,s in enumerate(starts):
        end=min(t,s+H);length=end-s
        assert end<=t and length in (24,H)
        target[i,:length]=obs[s:end];revealed[i,:length]=True
        contexts[i,:L+length]=obs[s-L:end];masks[i,:L+length]=mask[s-L:end]
        audit.append(dict(t=t,origin=s,target_end=end,revealed=length))
    _,spikes=repair(contexts,masks)
    valid=revealed&masks[:,L:]&~spikes[:,L:]
    return base,feat,mean,g,target,revealed,valid,audit
