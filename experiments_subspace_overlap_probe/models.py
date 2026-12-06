"""Pure task/reconstruction models for the option-one confirmation."""
from inherited_models import ROOT,L,H,SEED,Backbone,correlation_init
from inherited_models import ChannelCollaborator as OriginalCollaborator
import torch
from torch import nn
from torch.nn import functional as F

TWO_STAGE=['B2_Fair_MaskAug','M2_Ch3_SlowBase','M4_Dense_Exact','M4_Cluster_Hard','M4_Cluster_Full']
MODELS=['M0_DUET_ffill','M1_Ch3_Clip','B2_Fair_MaskAug','M2_Ch3_SlowBase','B3_CrossRidge_DUET','ChannelTokenFormer','M4_Dense_Exact','M4_Cluster_Hard','M4_Cluster_Full']
class SlowOnly(nn.Module):
    def __init__(self,n):
        super().__init__();self.tau_raw=nn.Parameter(torch.full((1,1,n),40.))
    def structure_loss(self):return self.tau_raw.sum()*0
    def forward(self,x,m,gap,mu,scale):
        decay=torch.exp(-gap/(F.softplus(self.tau_raw)+8.))
        reconstruction=decay*x+(1-decay)*mu
        fixed=torch.where(m,x,reconstruction)
        return fixed,reconstruction,reconstruction,torch.zeros_like(x),(reconstruction-mu)/scale
class FairMaskConv(nn.Module):
    def __init__(self,n):
        super().__init__();self.net=nn.Sequential(nn.Conv1d(3*n,16*n,5,padding=2,groups=n),nn.GELU(),
            nn.Conv1d(16*n,16*n,1,groups=n),nn.GELU(),nn.Conv1d(16*n,n,1,groups=n))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)
    def structure_loss(self):return self.net[-1].weight.sum()*0
    def forward(self,x,m,gap,mu,scale):
        b,l,n=x.shape
        pair=torch.stack([x,m.float(),gap.log1p()],dim=-1).permute(0,2,3,1).reshape(b,n*3,l)
        delta=self.net(pair).transpose(1,2)
        reconstruction=x+3*torch.tanh(delta/3)
        return torch.where(m,x,reconstruction),reconstruction,reconstruction,torch.zeros_like(x),delta
class Collaborator(OriginalCollaborator):
    def __init__(self,n,embedding,corr,kind,seed=2021):
        super().__init__(n,embedding,corr,'S4_Dense_Gated' if kind=='M4_Dense_Exact' else 'S4_Cluster_Full')
        self.variant=kind
        if kind in ('M4_Cluster_Hard','M4_Subspace_Hard'):self.top_m=1
        if kind in ('M4_Subspace_Full','M4_Subspace_Hard','M4_CapacityPool_Full'):
            gen=torch.Generator(device='cpu').manual_seed(seed+37129)
            self.loading_q=nn.Parameter(.25*torch.randn(n,self.k,generator=gen))
            self.pooling_mode='capacity' if kind=='M4_CapacityPool_Full' else 'subspace'
    def memberships(self):
        if self.variant not in ('M4_Cluster_Hard','M4_Subspace_Hard'):return super().memberships()
        score=F.normalize(self.E,dim=-1)@F.normalize(self.P,dim=-1).T
        soft=(score/.2).softmax(-1);hard=F.one_hot(soft.argmax(-1),self.k).to(soft.dtype)
        return self.gamma.sigmoid()[:,None]*(hard-soft.detach()+soft)
class ForecastModel(nn.Module):
    def __init__(self,n,kind,embedding,corr,seed):
        super().__init__();self.kind=kind;self.base=Backbone(n,96,seed,512);self.collab=None
        if kind=='M2_Ch3_SlowBase':self.collab=SlowOnly(n)
        elif kind=='B2_Fair_MaskAug':self.collab=FairMaskConv(n)
        elif kind.startswith('M4_'):self.collab=Collaborator(n,embedding,corr,kind,seed)
    def forward(self,x,m,gap,slow_mu,slow_scale):
        fixed,rec=(x,None) if self.collab is None else self.collab(x,m,gap,slow_mu,slow_scale)[:2]
        y,f,p,penalty=self.base(fixed)
        return y,f,p,penalty,rec,fixed
    def predict_causal(self,x,m,gap,slow_mu,slow_scale):
        assert not self.training
        parts=[self(x[i:i+1],m[i:i+1],gap[i:i+1],slow_mu[i:i+1],slow_scale[i:i+1]) for i in range(len(x))]
        return tuple(None if v[0] is None else torch.stack(v).mean() if v[0].ndim==0 else torch.cat(v,0) for v in zip(*parts))
def parameter_counts(model):
    c=model.collab
    rel={k:p.numel() for k,p in c.named_parameters() if k in ['E','P','gamma','A','W_lin','loading_q']} if c is not None else {}
    return dict(total_relation_parameters=sum(rel.values()),relation_breakdown=rel,
        collaborator_parameters=sum(p.numel() for p in c.parameters()) if c is not None else 0,
        total_model_parameters=sum(p.numel() for p in model.parameters()),
        added_loading_parameters=c.loading_q.numel() if c is not None and hasattr(c,'loading_q') else 0)
