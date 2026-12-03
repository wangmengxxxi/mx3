"""Independent strict-prefix Cluster-TTA probe. Original DUET sources stay untouched."""
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code' / 'DUET'))
from ts_benchmark.baselines.duet.models.duet_model import DUETModel

L = H = 96
SEED = 2021

def config(n, width=128):
    return SimpleNamespace(enc_in=n, seq_len=L, pred_len=H, d_model=width,
        d_ff=width*2, hidden_size=128, dropout=.1, fc_dropout=.1,
        e_layers=2, factor=3, output_attention=False, n_heads=8,
        activation='gelu', CI=True, noisy_gating=True, num_experts=4,
        k=2, moving_avg=25)

def ffill(x, mask):
    times = torch.arange(x.shape[1], device=x.device)[None, :, None]
    idx = torch.where(mask, times+1, 0).cummax(1).values
    padded = torch.cat([torch.zeros_like(x[:, :1]), x.masked_fill(~mask, 0)], 1)
    return padded.gather(1, idx)

def repair(x, mask, span=48):
    """Dual criteria, strictly earlier *valid observations* (not 48 time slots).

    mad_diff denotes median(abs(diff(consecutive valid observations))). No future
    information or synthetic corruption labels enter the detector. Warmup is 8.
    """
    z=x.transpose(1,2); m=mask.transpose(1,2); b,n,t=z.shape
    rank=m.long().cumsum(-1)
    prev=rank-m.long()
    packed=torch.full((b,n,t+1),float('nan'),device=x.device,dtype=x.dtype)
    packed.scatter_(-1,torch.where(m,rank,0),z.masked_fill(~m,float('nan')))
    packed[...,0]=float('nan')
    ids=(prev[...,None]-torch.arange(span,device=x.device)).clamp_min(0)
    history=packed.unsqueeze(2).expand(-1,-1,t,-1).gather(-1,ids)
    med=history.nanmedian(-1).values
    mad=(history-med[...,None]).abs().nanmedian(-1).values
    recent=history[...,:3].nanmedian(-1).values
    diff=(history[...,:-1]-history[...,1:]).abs().nanmedian(-1).values
    times=torch.arange(t,device=x.device)[None,None,:].expand(b,n,-1)
    last=torch.where(m,times+1,0).cummax(-1).values
    last_before=F.pad(last[...,:-1],(1,0))
    gap=(times+1-last_before).clamp_min(1)
    scale_long=(1.4826*mad).clamp_min(.05)
    scale_step=(1.4826*diff).clamp_min(.05)*gap.clamp_max(9).sqrt()
    ready=prev>=8
    spike=m & ready & ((z-med).abs()>3.5*scale_long) & ((z-recent).abs()>3.8*scale_step)
    clipped=torch.maximum(torch.minimum(z,recent+3*scale_step),recent-3*scale_step)
    # A non-triggering valid observation is preserved exactly, including real peaks.
    repaired=torch.where(spike,clipped,z).transpose(1,2)
    return ffill(repaired,mask),spike.transpose(1,2)

class Backbone(nn.Module):
    """Hooks expose fused and pre-denormalization features without replacing DUET."""
    def __init__(self, n, width=128):
        super().__init__()
        self.net = DUETModel(config(n, width))
        self.net.Channel_transformer.register_forward_hook(self._fusion)
        self.net.linear_head.register_forward_hook(self._head)

    def _fusion(self, module, inputs, output):
        self.feat = output[0]

    def _head(self, module, inputs, output):
        self.pre = output.transpose(1, 2)

    def forward(self, x):
        # Eval sampling uses a fixed common RNG state; all original mask operations remain.
        if not self.training:
            devices = [x.device.index] if x.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(SEED)
                y, penalty = self.net(x)
        else:
            y, penalty = self.net(x)
        return y, self.feat, self.pre, penalty

def descriptor(x, feat, period=24):
    d = x[:, period:] - x[:, :-period]
    g = torch.cat([x.mean(1), x.std(1), d.mean(1), d.std(1), feat.mean(1)], -1)
    return F.normalize(g, dim=-1)

class Adapter(nn.Module):
    def __init__(self, width, n):
        super().__init__()
        self.down = nn.Linear(width, 16)
        self.up = nn.Linear(16, H)
        self.bias = nn.Parameter(torch.zeros(1, H, n))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, feat):
        return self.up(F.gelu(self.down(feat))).transpose(1, 2) + self.bias

class Calibrator(nn.Module):
    def __init__(self, centers, width, n):
        super().__init__()
        self.register_buffer('centers', centers.clone())
        self.adapters = nn.ModuleList([Adapter(width, n) for _ in centers])

    def route(self, g):
        if len(self.adapters) == 1:
            return torch.ones(g.shape[0], 1, device=g.device)
        scores, ids = (g @ self.centers.T).topk(2, dim=-1)
        return torch.zeros(g.shape[0], len(self.adapters), device=g.device).scatter(
            1, ids, (scores/.07).softmax(-1))

    def forward(self, feat, u):
        out = torch.zeros(feat.shape[0], H, feat.shape[1], device=feat.device)
        # Skip inactive modules entirely, including their anchoring regularizer.
        for k, adapter in enumerate(self.adapters):
            if bool((u[:, k] > 0).any()):
                out = out + u[:, k, None, None] * adapter(feat)
        return out

class Online:
    """API receives prefix copies only. No clean labels or full arrays are retained."""
    def __init__(self, backbone, centers, n, width=128, robust=True, lr=.001):
        self.base = backbone.eval().requires_grad_(False)
        self.cal = Calibrator(centers, width, n).to(centers.device)
        self.optimizer = torch.optim.Adam(self.cal.parameters(), lr=lr)
        self.robust = robust
        self.updates = 0
        self.events = 0
        self.audit = []

    @torch.no_grad()
    def encode(self, obs, mask, starts, t):
        assert len(obs) == len(mask) == t
        starts = torch.as_tensor(starts, device=obs.device)
        ids = starts[:, None] - torch.arange(L, 0, -1, device=obs.device)
        assert int(ids.min()) >= 0 and int(ids.max()) < t
        x, _ = repair(obs[ids], mask[ids])
        y, feat, _, _ = self.base(x)
        g = descriptor(x, feat)
        return y.detach(), feat.detach(), self.cal.route(g).detach()

    @torch.no_grad()
    def feedback(self, obs, mask, t):
        assert len(obs) == len(mask) == t
        starts = [s for s in ([t-H-16*i for i in range(8)]+[t-32,t-16]) if s >= L]
        if not starts:
            return None
        start_tensor=torch.tensor(starts,device=obs.device)
        history_ids=start_tensor[:,None]-torch.arange(L,0,-1,device=obs.device)
        x,_=repair(obs[history_ids],mask[history_ids])
        y,feat,_,_=self.base(x)
        g=descriptor(x,feat)
        targets = torch.zeros_like(y)
        revealed = torch.zeros_like(y, dtype=torch.bool)
        # Batched contexts contain no index >=t. Padded suffixes are unobserved.
        contexts=torch.zeros(len(starts),L+H,obs.shape[1],device=obs.device)
        context_masks=torch.zeros_like(contexts,dtype=torch.bool)
        audit=[]
        for i, s in enumerate(starts):
            end = min(s+H, t)
            assert s < end <= t
            length = end-s
            targets[i, :length] = obs[s:end]
            revealed[i,:length]=True
            contexts[i,:L+length]=obs[s-L:end]
            context_masks[i,:L+length]=mask[s-L:end]
            audit.append(dict(t=t,origin=s,target_end=end,revealed=length))
        _,spikes=repair(contexts,context_masks)
        robust_valid=revealed & context_masks[:,L:] & ~spikes[:,L:]
        return (y.detach(),feat.detach(),g.detach(),targets,revealed,robust_valid,audit)

    def update(self, obs, mask, t, bundle=None):
        assert len(obs)==len(mask)==t
        bundle=self.feedback(obs,mask,t) if bundle is None else bundle
        if bundle is None: return
        y,feat,g,targets,revealed,robust_valid,audit=bundle
        u=self.cal.route(g).detach()
        valid=robust_valid if self.robust else revealed
        for i,entry in enumerate(audit):
            assert entry['t']==t and entry['target_end']<=t
            self.audit.append(dict(entry,valid=int(valid[i].sum())))
        if not bool(valid.any()):
            return
        active=(u>0).any(0)
        inactive_before={k:[p.detach().clone() for p in a.parameters()]
                         for k,a in enumerate(self.cal.adapters) if not bool(active[k])}
        for _ in range(2):
            self.optimizer.zero_grad(set_to_none=True)
            pred=y+self.cal(feat,u)
            loss=F.smooth_l1_loss(pred[valid],targets[valid])
            anchor=sum(p.square().sum() for k,a in enumerate(self.cal.adapters)
                       if bool(active[k]) for p in a.parameters())
            (loss+1e-4*anchor).backward()
            for k,a in enumerate(self.cal.adapters):
                if not bool(active[k]):
                    assert all(p.grad is None for p in a.parameters())
            self.optimizer.step()
            self.updates+=1
        for k,old in inactive_before.items():
            assert all(torch.equal(p,q) for p,q in zip(old,self.cal.adapters[k].parameters()))
        self.events+=1

    def step(self, obs_prefix, mask_prefix, t, update=False):
        assert len(obs_prefix) == len(mask_prefix) == t
        if update:
            self.update(obs_prefix, mask_prefix, t)
        y, feat, u = self.encode(obs_prefix, mask_prefix, [t], t)
        with torch.no_grad():
            return y + self.cal(feat, u), u
