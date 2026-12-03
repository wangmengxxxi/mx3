import copy
import json
from pathlib import Path
import unittest
import torch
from core import Backbone,SEED
from core_v4 import OnlineV4,DynamicPrototypes,basis_v4,causal_step

def byte_equal(a,b):return torch.equal(a.detach().contiguous().view(torch.uint8),b.detach().contiguous().view(torch.uint8))

class V4Tests(unittest.TestCase):
    def test_future_with_dynamic_slots(self):
        for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            torch.manual_seed(SEED)
            values=torch.randn(700,3,device=device);mask=torch.rand_like(values)>.3
            obs=values.masked_fill(~mask,0)
            base=Backbone(3,32).to(device).eval().requires_grad_(False)
            centers=torch.nn.functional.normalize(torch.randn(3,44,device=device),dim=-1)
            for t in (420,516):
                changed=obs.clone();changed[t:]=99999
                mm=mask.clone();mm[t:]=~mm[t:]
                # High test-only threshold forces reserved slot activation.
                initial=OnlineV4(32,3,centers,1.01,'TTA_Cluster_Full',.001,.001)
                a,b=copy.deepcopy(initial),copy.deepcopy(initial)
                for s in (t-48,t-24,t):
                    p,u=causal_step(a,base,obs[:s],mask[:s],s)
                    q,v=causal_step(b,base,changed[:s],mm[:s],s)
                    assert byte_equal(p,q) and float((p-q).abs().max())==0
                    assert byte_equal(u,v)
                    assert byte_equal(a.cal.router.centers,b.cal.router.centers)
                    assert byte_equal(a.cal.router.initialized,b.cal.router.initialized)
                    assert all(byte_equal(x,y) for x,y in zip(a.cal.parameters(),b.cal.parameters()))
                assert a.cal.router.initialized.all() and len(a.cal.router.events)==3

    def test_zero_and_inactive_with_momentum(self):
        torch.manual_seed(SEED)
        arm=OnlineV4(32,3,torch.randn(3,44),.1,'TTA_Cluster_Full',.001,.001)
        f=torch.randn(1,3,32);y=torch.randn(1,96,3);m=torch.randn(1,1,3);std=torch.ones_like(m)
        u=torch.tensor([[.2,.3,.5,0,0,0]])
        assert byte_equal(y,y+arm.cal(f,y,m,std,u))
        # Populate every module's Adam history, then verify inactive modules freeze.
        arm.cal(f,y,m,std,torch.ones(1,6)/6).sum().backward();arm.optimizer.step()
        old=[p.clone() for a in arm.cal.clusters[3:] for p in a.parameters()]
        arm.optimizer.zero_grad(set_to_none=True)
        arm.cal(f,y,m,std,u).sum().backward();arm.optimizer.step()
        assert all(p.grad is None for a in arm.cal.clusters[3:] for p in a.parameters())
        assert all(byte_equal(p,q) for p,q in zip(old,[p for a in arm.cal.clusters[3:] for p in a.parameters()]))
        basis=basis_v4();assert torch.allclose(basis@basis.T,torch.eye(8),atol=1e-6)
        router=DynamicPrototypes(torch.eye(3,8),-.1)
        weights=router.observe(torch.eye(1,8),1)
        assert weights[:,3:].count_nonzero()==0

    def test_eval_batch_semantics(self):
        torch.manual_seed(SEED);base=Backbone(3,32).eval();x=torch.randn(3,96,3)
        with torch.no_grad():
            singles=torch.cat([base(z[None])[0] for z in x]);batch=base(x)[0]
        # Report actual discrepancy, do not assert false batch invariance.
        V4Tests.batch_error=float((singles-batch).abs().max())
        assert torch.isfinite(batch).all()

    def test_actual_cached_route_pipeline(self):
        from run_v4_drift import extract
        torch.manual_seed(SEED)
        obs=torch.randn(650,3);mask=torch.rand_like(obs)>.3;obs=obs.masked_fill(~mask,0)
        changed=obs.clone();changed[420:]=99999
        altered=mask.clone();altered[420:]=~altered[420:]
        base=Backbone(3,32).eval().requires_grad_(False)
        centers=torch.nn.functional.normalize(torch.randn(3,44),dim=-1)
        a=extract(base,obs,mask,360,650,2,24,centers,1.01)
        b=extract(base,changed,altered,360,650,2,24,centers,1.01)
        count=len([t for t in a['origins'] if t<=420])
        assert byte_equal(a['route'][:count],b['route'][:count])
        initial=OnlineV4(32,3,centers,1.01,'TTA_Cluster_Full',.001,.001)
        x,y=copy.deepcopy(initial),copy.deepcopy(initial)
        for i,t in enumerate(a['origins'][:count]):
            if t in a['packs']:
                x.update(a['packs'][t],a['pack_routes'][t])
                y.update(b['packs'][t],b['pack_routes'][t])
            p=x.predict(a['entries'][t],a['route'][i:i+1])
            q=y.predict(b['entries'][t],b['route'][i:i+1])
            assert byte_equal(p,q)
            assert all(byte_equal(p,q) for p,q in zip(x.cal.parameters(),y.cal.parameters()))

if __name__=='__main__':
    torch.set_num_threads(2)
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(V4Tests))
    out=Path(__file__).with_name('runs_v4_drift')/'logs';out.mkdir(parents=True,exist_ok=True)
    (out/'causality.json').write_text(json.dumps(dict(passed=result.wasSuccessful(),tests=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),max_abs_future_error=0.0 if result.wasSuccessful() else None,
        eval_batch_vs_single_max_error=getattr(V4Tests,'batch_error',None),
        selected_encoding='single-sample, identical static/online cache',devices=['cpu']+(['cuda'] if torch.cuda.is_available() else [])),indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
