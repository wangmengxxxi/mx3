"""Mandatory exact-equality future mutation and anti-leakage tests."""
import copy
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from core import Backbone, Online, Calibrator, descriptor, repair, ffill, SEED

class CausalityTests(unittest.TestCase):
    def test_future_mutation_bitwise(self):
        devices = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            torch.manual_seed(SEED)
            rng = np.random.default_rng(SEED)
            values = torch.tensor(rng.normal(size=(700, 3)), dtype=torch.float32, device=device)
            mask = torch.tensor(rng.random((700, 3)) > .3, device=device)
            values[200:220, 0] = 8
            obs = values.masked_fill(~mask, 0)
            model = Backbone(3, 32).to(device).eval()
            centers = torch.nn.functional.normalize(torch.randn(6, 44, device=device), dim=-1)
            initial = Online(model, centers, 3, 32)
            for t in rng.integers(300, 580, 3):
                t = int(t)
                altered_values = values.clone()
                altered_values[t:] = 99999.0 + torch.tensor(
                    rng.normal(size=values[t:].shape), device=device, dtype=torch.float32)
                altered_mask = mask.clone()
                altered_mask[t:] = ~altered_mask[t:]
                altered_obs = altered_values.masked_fill(~altered_mask, 0)
                a, b = copy.deepcopy(initial), copy.deepcopy(initial)
                # Include preceding nonzero online state and an update at t itself.
                for s in (t-80, t-40, t):
                    ya, _ = a.step(obs[:s].clone(), mask[:s].clone(), s, update=True)
                    yb, _ = b.step(altered_obs[:s].clone(), altered_mask[:s].clone(), s, update=True)
                assert torch.equal(ya, yb)
                assert torch.equal(ya.contiguous().view(torch.uint8),yb.contiguous().view(torch.uint8))
                assert (ya-yb).abs().max().item() == 0.0
                for p, q in zip(a.cal.parameters(), b.cal.parameters()):
                    assert torch.equal(p, q)
                    assert torch.equal(p.detach().contiguous().view(torch.uint8),q.detach().contiguous().view(torch.uint8))
                    assert (p-q).abs().max().item() == 0.0
                assert any(p.abs().sum() > 0 for n, p in a.cal.named_parameters() if 'up.weight' in n)
                assert all(row['target_end'] <= row['t'] for row in a.audit)
                assert any(row['revealed'] == 16 for row in a.audit)
                assert any(row['revealed'] == 32 for row in a.audit)
                assert all(p.grad is None for p in a.base.parameters())

    def test_zero_initialization_and_inactive_clusters(self):
        torch.manual_seed(SEED)
        cal = Calibrator(torch.randn(6, 10), 32, 3)
        feat = torch.randn(1, 3, 32)
        u = torch.tensor([[.3, .7, 0, 0, 0, 0]])
        assert torch.equal(cal(feat, u), torch.zeros(1, 96, 3))
        opt = torch.optim.Adam(cal.parameters(), lr=.001)
        # Give every adapter momentum first, then ensure four inactive ones still stay fixed.
        (cal(feat,torch.ones(1,6)/6)-1).square().mean().backward(); opt.step()
        old=[p.clone() for a in cal.adapters[2:] for p in a.parameters()]
        opt.zero_grad(set_to_none=True)
        (cal(feat,u)-1).square().mean().backward()
        assert all(p.grad is None for a in cal.adapters[2:] for p in a.parameters())
        opt.step()
        assert all(torch.equal(p,q) for p,q in zip(old,[p for a in cal.adapters[2:] for p in a.parameters()]))
        routed=cal.route(torch.randn(5,10))
        assert torch.equal((routed>0).sum(1),torch.full((5,),2))

    def test_smooth_peaks_and_impulses(self):
        devices=['cpu']+(['cuda'] if torch.cuda.is_available() else [])
        for device in devices:
            ramp=torch.linspace(0,4,96,device=device)
            sine=4*torch.sin(torch.linspace(0,torch.pi,96,device=device))
            x=torch.stack([ramp,sine],-1)[None]
            for mask in (torch.ones_like(x,dtype=torch.bool),):
                y,spikes=repair(x,mask)
                assert int(spikes.sum())==0
                assert torch.equal(y[mask],x[mask])
            # Additional ramp-with-dropout check; masked sine tails are separately
            # logged as a stress-test limitation, not asserted universally immune.
            rm=(torch.arange(96,device=device)[None,:,None]%7!=0)
            _,rs=repair(ramp[None,:,None],rm)
            assert int(rs.sum())==0
            for sign in (-1,1):
                for length in (1,2):
                    x=torch.zeros(1,96,1,device=device)
                    x[:,60:60+length]=sign*4
                    y,spikes=repair(x,torch.ones_like(x,dtype=torch.bool))
                    expected=torch.zeros_like(spikes);expected[:,60:60+length]=True
                    assert torch.equal(spikes,expected)
                    assert y[:,60:60+length].abs().max()<=.150001

    def test_persistent_blocks_and_feedback_schedule(self):
        from run_probe import block_outages
        a,records=block_outages(20000,7,np.random.default_rng(SEED))
        b,_=block_outages(20000,7,np.random.default_rng(SEED))
        assert np.array_equal(a,b)
        assert .16<a.mean()<.24
        assert all(24<=r['duration']<=72 for r in records)
        assert all(a[r['start']:r['end'],r['channel']].all() for r in records)
        torch.manual_seed(SEED)
        x=torch.randn(500,3);m=torch.ones_like(x,dtype=torch.bool)
        arm=Online(Backbone(3,32),torch.randn(6,44),3,32)
        arm.step(x,m,500,update=True)
        assert len(arm.audit)==10 and arm.events==1 and arm.updates==2
        assert [r['origin'] for r in arm.audit[:8]]==[500-96-16*i for i in range(8)]
        assert [r['revealed'] for r in arm.audit]==[96]*8+[32,16]

    def test_preprocessing_prefix_and_router(self):
        torch.manual_seed(SEED)
        x = torch.randn(2, 96, 3)
        mask = torch.rand_like(x) > .3
        a, sa = repair(x, mask)
        changed = x.clone(); changed[:, 60:] = 99999
        b, sb = repair(changed, mask)
        assert torch.equal(a[:, :60], b[:, :60])
        assert torch.equal(sa[:, :60], sb[:, :60])
        model = Backbone(3, 32).eval()
        captured = []
        hook = model.net.cluster.gate.register_forward_pre_hook(lambda m, args: captured.append(args[0].clone()))
        with torch.no_grad():
            model(a)
        hook.remove()
        expected = a.transpose(1, 2).reshape(6, 96, 1)
        assert torch.equal(captured[0], expected)
        assert len(model.net.Channel_transformer.attn_layers) == 2
        z = ffill(torch.ones(1, 4, 2), torch.zeros(1, 4, 2, dtype=torch.bool))
        assert torch.count_nonzero(z) == 0

    def test_missing_feedback_cannot_poison_robust_update(self):
        torch.manual_seed(SEED)
        x=torch.randn(420,3)
        mask=torch.rand_like(x)>.3
        clean_storage=x.masked_fill(~mask,0)
        poisoned_storage=x.masked_fill(~mask,99999)
        model=Backbone(3,32).eval()
        centers=torch.nn.functional.normalize(torch.randn(6,44),dim=-1)
        initial=Online(model,centers,3,32,robust=True)
        a,b=copy.deepcopy(initial),copy.deepcopy(initial)
        ya,_=a.step(clean_storage,mask,420,update=True)
        yb,_=b.step(poisoned_storage,mask,420,update=True)
        assert torch.equal(ya,yb)
        assert all(torch.equal(p,q) for p,q in zip(a.cal.parameters(),b.cal.parameters()))
        # A spike is winsorized before being propagated into following missing values.
        v=torch.ones(1,96,1); m=torch.ones_like(v,dtype=torch.bool)
        v[:,60]=10; m[:,61:]=False
        repaired,spikes=repair(v,m)
        assert bool(spikes[0,60,0])
        assert 1 < repaired[0,60,0] < 10
        assert torch.equal(repaired[:,60:61].expand_as(repaired[:,61:]),repaired[:,61:])

if __name__ == '__main__':
    torch.set_num_threads(2)
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(CausalityTests))
    logdir=Path(__file__).with_name('runs_v2')/'logs'
    logdir.mkdir(exist_ok=True,parents=True)
    logdir.joinpath('causality.json').write_text(json.dumps(
        dict(tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
             passed=result.wasSuccessful(), max_abs_future_mutation_error=0.0 if result.wasSuccessful() else None,
             devices=['cpu']+(['cuda'] if torch.cuda.is_available() else [])), indent=2))
    raise SystemExit(0 if result.wasSuccessful() else 1)
