"""V4 multi-harmonic smooth calibration with causal unsupervised prototype slots."""
import torch
from torch import nn
from torch.nn import functional as F
from core import H,L,repair

def basis_v4():
    tau=torch.arange(H,dtype=torch.float64)/H
    columns=[torch.ones_like(tau),tau]
    for harmonic in (1,4,8):
        columns.extend([torch.cos(2*torch.pi*harmonic*tau),torch.sin(2*torch.pi*harmonic*tau)])
    q,_=torch.linalg.qr(torch.stack(columns,1))
    return q.T.float()

def descriptor_v4(x,feat,period=24):
    diff=x[:,period:]-x[:,:-period]
    stats=torch.cat([x.mean(1),x.std(1),diff.mean(1),diff.std(1)],-1)
    return F.normalize(torch.cat([.7071*F.normalize(stats,dim=-1),
                                  .7071*F.normalize(feat.mean(1),dim=-1)],-1),dim=-1)

class CompactAdapterV4(nn.Module):
    def __init__(self,width,n):
        super().__init__()
        self.offset=nn.Parameter(torch.zeros(1,1,n))
        self.scale_delta=nn.Parameter(torch.zeros(1,1,n))
        self.channel_wave=nn.Parameter(torch.zeros(1,n,8))
        self.down=nn.Linear(width,8)
        self.up_basis=nn.Linear(8,8,bias=False)
        nn.init.zeros_(self.up_basis.weight)
        self.register_buffer('basis',basis_v4())

    def forward(self,feat,base,mean,std):
        wave=((self.channel_wave+self.up_basis(F.gelu(self.down(feat))))@self.basis).transpose(1,2)
        return self.offset+self.scale_delta*(base-mean)+std*wave

    def anchor(self):
        return sum((p-self.initial[name]).square().sum() for name,p in self.named_parameters())

class DynamicPrototypes(nn.Module):
    def __init__(self,centers,tau_new):
        super().__init__()
        assert centers.shape[0]==3
        self.register_buffer('centers',torch.cat([centers.clone(),torch.zeros_like(centers)],0))
        self.register_buffer('initialized',torch.tensor([True,True,True,False,False,False],device=centers.device))
        self.tau_new=float(tau_new);self.events=[];self.last_t=-1

    @torch.no_grad()
    def route(self,g):
        active=self.initialized.nonzero().flatten()
        scores,which=(g@self.centers[active].T).topk(min(3,len(active)),-1)
        ids=active[which]
        return torch.zeros(g.shape[0],6,device=g.device).scatter(1,ids,(scores/.12).softmax(-1))

    @torch.no_grad()
    def observe(self,g,t):
        assert g.shape[0]==1 and t>self.last_t
        self.last_t=int(t)
        scores=g@self.centers[self.initialized].T
        max_similarity=float(scores.max())
        if bool((~self.initialized).any()) and max_similarity<self.tau_new:
            k=int((~self.initialized).nonzero()[0])
            self.centers[k].copy_(g[0]);self.initialized[k]=True
            self.events.append(dict(t=int(t),slot=k,nearest_similarity=max_similarity,threshold=self.tau_new))
        active=self.initialized.nonzero().flatten()
        best=int(active[(g@self.centers[active].T).argmax()])
        self.centers[best].copy_(F.normalize(.995*self.centers[best]+.005*g[0],dim=0))
        return self.route(g)

class CalibratorV4(nn.Module):
    def __init__(self,width,n,centers,tau,clustered):
        super().__init__()
        self.global_adapter=CompactAdapterV4(width,n)
        self.clusters=nn.ModuleList([CompactAdapterV4(width,n) for _ in range(6)] if clustered else [])
        self.router=DynamicPrototypes(centers,tau)

    def forward(self,feat,base,mean,std,u):
        result=self.global_adapter(feat,base,mean,std)
        for k,a in enumerate(self.clusters):
            if bool((u[:,k]>0).any()):result=result+u[:,k,None,None]*a(feat,base,mean,std)
        return result

class OnlineV4:
    def __init__(self,width,n,centers,tau,kind,lr,anchor):
        self.cal=CalibratorV4(width,n,centers,tau,kind=='TTA_Cluster_Full').to(centers.device)
        for a in [self.cal.global_adapter,*self.cal.clusters]:
            a.initial={name:p.detach().clone() for name,p in a.named_parameters()}
        self.optimizer=torch.optim.Adam(self.cal.parameters(),lr=lr)
        self.kind=kind;self.anchor=anchor;self.events=0;self.updates=0;self.audit=[]

    def update(self,pack,u=None):
        base,feat,mean,std,g,target,revealed,valid,audit=pack
        if u is None:u=self.cal.router.route(g)
        mask=revealed if self.kind=='TTA_Naive_K1' else valid
        self.audit.extend(audit)
        if not bool(mask.any()):return
        inactive={k:[p.detach().clone() for p in a.parameters()] for k,a in enumerate(self.cal.clusters)
                  if not bool((u[:,k]>0).any())}
        for _ in range(2):
            self.optimizer.zero_grad(set_to_none=True)
            pred=base+self.cal(feat,base,mean,std,u)
            loss=.5*F.mse_loss(pred[mask],target[mask])+.5*F.smooth_l1_loss(pred[mask],target[mask])
            reg=self.cal.global_adapter.anchor()
            for k,a in enumerate(self.cal.clusters):
                if k not in inactive:reg=reg+3*a.anchor()
            total=loss+self.anchor*reg
            assert torch.isfinite(total)
            total.backward();torch.nn.utils.clip_grad_norm_(self.cal.parameters(),1.0)
            for k in inactive:assert all(p.grad is None for p in self.cal.clusters[k].parameters())
            self.optimizer.step();self.updates+=1
        for k,old in inactive.items():
            assert all(torch.equal(p.detach().contiguous().view(torch.uint8),q.detach().contiguous().view(torch.uint8))
                       for p,q in zip(old,self.cal.clusters[k].parameters()))
        self.events+=1

    @torch.no_grad()
    def predict(self,entry,u):
        base,feat,mean,std,g=entry
        return base+self.cal(feat,base,mean,std,u)

@torch.no_grad()
def encode_v4(base,obs,mask,s):
    assert len(obs)==len(mask)==s and s>=L
    x,m=obs[-L:][None],mask[-L:][None]
    fixed,_=repair(x,m)
    y,feat,_,_=base(fixed)
    count=m.sum(1,keepdim=True).clamp_min(1)
    mean=(fixed*m).sum(1,keepdim=True)/count
    std=(((fixed-mean).square()*m).sum(1,keepdim=True)/count).sqrt().clamp_min(.1)
    return y.detach(),feat.detach(),mean.detach(),std.detach(),descriptor_v4(fixed,feat).detach()

@torch.no_grad()
def feedback_v4(obs,mask,t,entries):
    assert len(obs)==len(mask)==t
    starts=[t-H-24*i for i in range(6)]+[t-24]
    assert min(starts)>=L
    base,feat,mean,std,g=[torch.cat([entries[s][j] for s in starts]) for j in range(5)]
    target=torch.zeros_like(base);revealed=torch.zeros_like(base,dtype=torch.bool)
    contexts=torch.zeros(len(starts),L+H,obs.shape[1],device=obs.device)
    masks=torch.zeros_like(contexts,dtype=torch.bool);audit=[]
    for i,s in enumerate(starts):
        end=min(t,s+H);length=end-s
        assert end<=t and length in (H,24)
        target[i,:length]=obs[s:end];revealed[i,:length]=True
        contexts[i,:L+length]=obs[s-L:end];masks[i,:L+length]=mask[s-L:end]
        audit.append(dict(t=t,origin=s,target_end=end,revealed=length))
    _,spikes=repair(contexts,masks)
    return base,feat,mean,std,g,target,revealed,revealed&masks[:,L:]&~spikes[:,L:],audit

def causal_step(arm,base,obs,mask,t,update=True):
    """Live prefix API used by mutation tests; no scorer or clean argument."""
    assert len(obs)==len(mask)==t
    entry=encode_v4(base,obs,mask,t)
    u=arm.cal.router.observe(entry[-1],t)
    if update:
        starts=[t-H-24*i for i in range(6)]+[t-24]
        entries={s:encode_v4(base,obs[:s],mask[:s],s) for s in starts}
        arm.update(feedback_v4(obs,mask,t,entries))
    return arm.predict(entry,u),u
