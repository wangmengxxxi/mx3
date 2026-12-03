"""Offline-only detector diagnostics. Injection oracle is NEVER passed to Online.

Compare both repairs on identical V2 input windows, scoring only each window's
last point to avoid counting one physical observation many times.
"""
import importlib.util
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from core import repair,SEED
from run_probe import OUT,load,block_outages,windows

def main():
    torch.set_num_threads(2)
    root=Path(__file__).resolve().parent
    spec=importlib.util.spec_from_file_location('first_round_core',root/'source_v1'/'core.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    rows=[]
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for name in ('ETTh1','Weather','AQShunyi'):
        for scenario in ('C1','C2'):
            d=load(name,scenario,device);shape=d['obs'].shape
            rng=np.random.default_rng(SEED)
            rng.choice(shape[1],max(1,round(.3*shape[1])),replace=False)
            if scenario=='C1':
                rng.random(shape);draw=rng.random(shape);prob=.08
            else:
                block_outages(*shape,rng);rng.random(shape);draw=rng.random(shape);prob=.02
            injected=torch.tensor((draw<prob/2)|(draw>=1-prob/2),device=device)
            # Verify the offline oracle against clean/observed values before scoring it.
            finite=d['mask'] & d['clean'].isfinite()
            altered=(d['obs']-d['clean']).abs()>1e-4
            assert torch.equal(altered[finite],injected[finite])
            origins=torch.arange(d['val_end'],shape[0]-96+1,2,device=device)
            for version,fn in [('v1',old.repair),('v2',repair)]:
                tp=fp=visible=negative=detected=0
                for batch in origins.split(64):
                    _,spikes=fn(windows(d['obs'],batch),windows(d['mask'],batch))
                    p=spikes[:,-1];truth=injected[batch-1];valid=d['mask'][batch-1]
                    tp+=int((p&truth&valid).sum());fp+=int((p&~truth&valid).sum())
                    visible+=int((truth&valid).sum());negative+=int((~truth&valid).sum())
                    detected+=int(p.sum())
                rows.append(dict(dataset=name,scenario=scenario,repair=version,
                    scope='test_history_last_point_at_stride2_origins',true_positive=tp,false_positive=fp,
                    visible_injected=visible,observed_noninjected=negative,detected=detected,
                    injected_recall=tp/visible if visible else None,
                    noninjected_false_positive_rate=fp/negative if negative else None,
                    precision=tp/detected if detected else None))
    pd.DataFrame(rows).to_csv(OUT/'tables'/'repair_diagnostics.csv',index=False)
    fixtures=[]
    for device_name in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
        ramp=torch.linspace(0,4,96,device=device_name);sine=4*torch.sin(torch.linspace(0,torch.pi,96,device=device_name))
        for label,v in [('ramp',ramp),('sine',sine)]:
            for missing in (False,True):
                x=v[None,:,None];m=torch.ones_like(x,dtype=torch.bool)
                if missing:m[:,::7]=False
                y,spikes=repair(x,m)
                fixtures.append(dict(device=device_name,fixture=label,missing_every7=missing,
                    false_positives=int(spikes.sum()),indices=torch.nonzero(spikes).cpu().tolist()))
    (OUT/'logs'/'repair_fixtures.json').write_text(json.dumps(fixtures,indent=2))
    print('Offline detector diagnostics complete; oracle never used for training or adaptation')

if __name__=='__main__':main()
