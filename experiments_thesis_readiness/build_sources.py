"""One-time local derivation of audited v2 helpers; never writes source directories."""
from pathlib import Path
import hashlib,json
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
assert not (HERE/'models.py').exists(), 'One-time derivation already performed; refusing to overwrite sources or original manifest'
protected=['code/DUET','experiments_mvp','experiments_cluster_tta','experiments_channel_cluster_s4']
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for d in protected for p in (ROOT/d).rglob('*') if p.is_file()}
(HERE/'protected_before.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
s=(ROOT/'experiments_channel_cluster_s4/v2/channel_cluster_collab.py').read_text(encoding='utf-8')
s=s.replace('parents[2]','parents[1]').replace("MODELS = ['B0','B1','S3_Base','S4_Dense_NoCluster','S4_Cluster_Full']", "MODELS = ['DUET_ffill','S3_Base','S4_LinearLOO_NoCluster','S4_Dense_NoGate','S4_Dense_Gated','S4_Cluster_Full']")
a=s.index('def correlation_init');b=s.index('class ChannelCollaborator')
s=s[:a]+'''def correlation_init(train, seed=2021):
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

'''+s[b:]
s=s.replace('corr,dense=False','corr,kind').replace('self.k=min(n,int(np.ceil(np.sqrt(n)))+1); self.d=16; self.dense=dense','self.k=min(n,max(4,int(np.ceil(np.sqrt(n)))+2)); self.d=16; self.kind=kind; self.top_m=2 if n<=21 else 3')
s=s.replace("self.gamma=nn.Parameter(torch.logit(((rmax-.15)/.75).clamp(.02,.95)))", "if kind in ('S4_Dense_Gated','S4_Cluster_Full'):\n            self.gamma=nn.Parameter(torch.logit(((rmax-.15)/.75).clamp(.02,.95)))")
s=s.replace('if dense:\n            self.A', "if kind=='S4_LinearLOO_NoCluster':\n            self.W_lin=nn.Parameter(torch.randn(n,n)/np.sqrt(max(n-1,1)))\n        elif kind in ('S4_Dense_NoGate','S4_Dense_Gated'):\n            self.A")
s=s.replace('score.topk(2,dim=-1)','score.topk(self.top_m,dim=-1)').replace('if self.dense:return self.a*0',"if self.kind!='S4_Cluster_Full':return self.a*0")
s=s.replace('if self.dense:\n            weights=',"if self.kind=='S4_LinearLOO_NoCluster':\n            w=(self.W_lin*self.offdiag)[None,None]*m[:,:,None,:].float()\n            c=torch.einsum('blij,bljd->blid',w,h)/max(n-1,1)\n            conf=(m.float().sum(-1,keepdim=True)-m.float())/max(n-1,1)\n        elif self.kind in ('S4_Dense_NoGate','S4_Dense_Gated'):\n            weights=")
s=s.replace('            gates=self.gamma.sigmoid()\n            weights=weights*gates[:,None]*gates[None,:]',"            if self.kind=='S4_Dense_Gated':\n                gates=self.gamma.sigmoid()\n                weights=weights*gates[:,None]*gates[None,:]")
s=s.replace('def __init__(self,n,width=512):','def __init__(self,n,horizon,seed,width=512):').replace('super().__init__()\n        cfg=', 'super().__init__()\n        self.seed=seed\n        cfg=').replace('pred_len=H','pred_len=horizon').replace('torch.manual_seed(SEED); y,p=self.net(x)','torch.manual_seed(self.seed); y,p=self.net(x)')
s=s.replace('def __init__(self,n,kind,embedding,corr,width=512):','def __init__(self,n,kind,embedding,corr,horizon=96,seed=2021,width=512):').replace('Backbone(n,width)','Backbone(n,horizon,seed,width)').replace("ChannelCollaborator(n,embedding,corr,kind=='S4_Dense_NoCluster')",'ChannelCollaborator(n,embedding,corr,kind)')
(HERE/'models.py').write_text(s,encoding='utf-8')
p=(ROOT/'experiments_channel_cluster_s4/v2/protocol.py').read_text(encoding='utf-8').replace('from channel_cluster_collab import','from models import')
p=p[:p.index('def load_dataset')]
(HERE/'protocol.py').write_text(p,encoding='utf-8')
r=(ROOT/'experiments_channel_cluster_s4/v2/run_experiment.py').read_text(encoding='utf-8')
a=r.index('def augment(');b=r.index('\ndef train(',a)
(HERE/'augmentation.py').write_text('import numpy as np\nimport torch\nL=96\n\n'+r[a:b],encoding='utf-8')
ignore=ROOT/'.gitignore'
with ignore.open('ab') as f:f.write(b'\n/experiments_thesis_readiness/data_cache/\n/experiments_thesis_readiness/runs/cache/\n')
