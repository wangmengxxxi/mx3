"""Stage A adapters; all changes are isolated from protected source trees."""
from inherited_models import ROOT, L, H, SEED, correlation_init, Backbone
from inherited_models import ChannelCollaborator as OriginalCollaborator
from inherited_models import ForecastModel as OriginalForecast
import torch
from torch import nn
from torch.nn import functional as F

COLLAB = ['A0_SlowBase_Only','A1_LinearLOO','A2_Dense_Exact','A3_LowRank_PlusConv',
          'A4_Cluster_Hard','A5_Cluster_Random','S4_Cluster_Full']
FFILL = ['B1_DUET_ffill','B3_Impute_Linear_DUET','S3_AlignOnly']
ALIGN = ['S3_Base','S3_AlignOnly'] + COLLAB

class SlowOnly(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.tau_raw=nn.Parameter(torch.full((1,1,n),40.))
    def structure_loss(self):return self.tau_raw.sum()*0
    def forward(self,x,m,gap,mu,scale):
        decay=torch.exp(-gap/(F.softplus(self.tau_raw)+8.))
        fixed=torch.where(m,x,decay*x+(1-decay)*mu)
        return fixed,fixed,fixed,torch.zeros_like(x),(fixed-mu)/scale

class Collaborator(OriginalCollaborator):
    def __init__(self,n,embedding,corr,kind):
        mapped={'A1_LinearLOO':'S4_LinearLOO_NoCluster','A2_Dense_Exact':'S4_Dense_Gated'}.get(kind,'S4_Cluster_Full')
        super().__init__(n,embedding,corr,mapped)
        self.variant=kind
        if kind=='A4_Cluster_Hard':self.top_m=1
        if kind=='A5_Cluster_Random':
            nn.init.orthogonal_(self.E);nn.init.orthogonal_(self.P)
            self.E.requires_grad_(False);self.P.requires_grad_(False)
    def memberships(self):
        if self.variant=='A3_LowRank_PlusConv':
            prob=(self.E@self.P.T/.2).softmax(-1)
        elif self.variant=='A4_Cluster_Hard':
            score=F.normalize(self.E,dim=-1)@F.normalize(self.P,dim=-1).T
            soft=(score/.2).softmax(-1)
            hard=F.one_hot(soft.argmax(-1),self.k).to(soft.dtype)
            prob=hard-soft.detach()+soft
        else:return super().memberships()
        return self.gamma.sigmoid()[:,None]*prob
    def structure_loss(self):
        if self.variant in ('A3_LowRank_PlusConv','A5_Cluster_Random'):return self.a*0
        return super().structure_loss()

class ForecastModel(OriginalForecast):
    def __init__(self,n,kind,embedding,corr):
        nn.Module.__init__(self)
        self.kind=kind;self.base=Backbone(n,96,2021,512);self.collab=None
        if kind in COLLAB:
            self.collab=SlowOnly(n) if kind=='A0_SlowBase_Only' else Collaborator(n,embedding,corr,kind)
        self.fusion=None
        if kind=='B2_DUET_MaskAug':
            self.fusion=nn.Conv1d(3*n,n,1,groups=n)
            nn.init.zeros_(self.fusion.weight);nn.init.zeros_(self.fusion.bias)
    def reconstruct(self,x,m,gap,slow_mu,slow_scale):
        if self.collab is not None:return self.collab(x,m,gap,slow_mu,slow_scale)
        if self.fusion is not None:
            b,l,n=x.shape
            features=torch.stack([x,m.float(),gap.log1p()],dim=-1).permute(0,2,3,1).reshape(b,3*n,l)
            x=x+self.fusion(features).transpose(1,2)
        return x,None,None,None,None

def parameter_counts(model):
    c=model.collab
    rel={k:p.numel() for k,p in c.named_parameters() if k in ['E','P','gamma','A','W_lin']} if c is not None else {}
    return dict(total_relation_parameters=sum(rel.values()),relation_breakdown=rel,
        collaborator_parameters=sum(p.numel() for p in c.parameters()) if c is not None else 0,
        temporal_parameters=sum(p.numel() for k,p in c.named_parameters() if k.startswith('temporal_')) if c is not None else 0,
        total_model_parameters=sum(p.numel() for p in model.parameters()),
        trainable_model_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
