import copy
import json
from pathlib import Path
import unittest
import torch
from core import Backbone,SEED,Adapter
from core_v3 import OnlineV3,CompactAdapter,smooth_basis,encode,feedback

class V3Tests(unittest.TestCase):
    def test_future_mutation(self):
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            torch.manual_seed(SEED)
            values=torch.randn(700,3,device=device);mask=torch.rand_like(values)>.3
            base=Backbone(3,32).to(device).eval().requires_grad_(False)
            centers=torch.nn.functional.normalize(torch.randn(6,44,device=device),dim=-1)
            for t in (420,508):
                other=values.clone();other[t:]=99999
                mm=mask.clone();mm[t:]=~mm[t:]
                initial=OnlineV3(32,3,centers,'TTA_Cluster_Full',.00015,.01)
                a,b=copy.deepcopy(initial),copy.deepcopy(initial)
                for now in (t-24,t):
                    starts=[now-96-24*i for i in range(6)]+[now-24,now]
                    ea={s:encode(base,values[:s].masked_fill(~mask[:s],0),mask[:s],s) for s in starts}
                    eb={s:encode(base,other[:s].masked_fill(~mm[:s],0),mm[:s],s) for s in starts}
                    a.update(feedback(values[:now].masked_fill(~mask[:now],0),mask[:now],now,ea))
                    b.update(feedback(other[:now].masked_fill(~mm[:now],0),mm[:now],now,eb))
                    ya,_=a.predict(ea[now]);yb,_=b.predict(eb[now])
                assert torch.equal(ya.contiguous().view(torch.uint8),yb.contiguous().view(torch.uint8))
                assert float((ya-yb).abs().max())==0
                for p,q in zip(a.cal.parameters(),b.cal.parameters()):
                    assert torch.equal(p.detach().contiguous().view(torch.uint8),q.detach().contiguous().view(torch.uint8))
                assert all(r['target_end']<=r['t'] for r in a.audit)

    def test_zero_smooth_and_inactive_with_momentum(self):
        torch.manual_seed(SEED);centers=torch.randn(6,44)
        arm=OnlineV3(32,3,centers,'TTA_Cluster_Full',.001,.01)
        f=torch.randn(1,3,32);y=torch.randn(1,96,3);m=torch.randn(1,1,3)
        u=torch.tensor([[.2,.3,.5,0,0,0]])
        assert torch.equal(arm.cal(f,y,m,u),torch.zeros_like(y))
        # Populate momentum in every cluster, then only the first three activate.
        arm.cal(f,y,m,torch.ones(1,6)/6).sum().backward();arm.optimizer.step()
        old=[p.clone() for a in arm.cal.clusters[3:] for p in a.parameters()]
        arm.optimizer.zero_grad(set_to_none=True)
        arm.cal(f,y,m,u).sum().backward();arm.optimizer.step()
        assert all(p.grad is None for a in arm.cal.clusters[3:] for p in a.parameters())
        assert all(torch.equal(p,q) for p,q in zip(old,[p for a in arm.cal.clusters[3:] for p in a.parameters()]))
        basis=smooth_basis();assert torch.allclose(basis@basis.T,torch.eye(4),atol=1e-6)
        assert (basis[:,16]-basis[:,15]).abs().max()<.04

    def test_prefix_feedback_partial_and_batch_equivalence(self):
        torch.manual_seed(SEED)
        base=Backbone(3,32).eval().requires_grad_(False)
        values=torch.randn(500,3);mask=torch.rand_like(values)>.3
        obs=values.masked_fill(~mask,0);t=500
        starts=[t-96-24*i for i in range(6)]+[t-24,t]
        entries={s:encode(base,obs[:s],mask[:s],s) for s in starts}
        pack=feedback(obs,mask,t,entries)
        assert [r['revealed'] for r in pack[-1]]==[96]*6+[24]
        poisoned=obs.clone();poisoned[~mask]=99999
        second={s:encode(base,poisoned[:s],mask[:s],s) for s in starts}
        other=feedback(poisoned,mask,t,second)
        centers=torch.randn(6,44)
        torch.manual_seed(SEED);a=OnlineV3(32,3,centers,'TTA_Cluster_Full',.0004,.01)
        b=copy.deepcopy(a);a.update(pack);b.update(other)
        assert all(torch.equal(p,q) for p,q in zip(a.cal.parameters(),b.cal.parameters()))
        single,_=a.predict(entries[t])
        batched,_=a.predict([torch.cat([v,v]) for v in entries[t]])
        assert torch.allclose(single,batched[:1],atol=1e-6)

if __name__=='__main__':
    torch.set_num_threads(2)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(V3Tests))
    path=Path(__file__).with_name('runs_v3')/'logs';path.mkdir(parents=True,exist_ok=True)
    (path/'causality.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),max_abs_error=0.0 if result.wasSuccessful() else None),indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
