"""Post-run assertions on every trained real-data cell and exported metric identities."""
import copy
import json
import numpy as np
import pandas as pd
import torch
from core import Backbone, Online, SEED
from run_probe import OUT, load

def main():
    torch.set_num_threads(2)
    rng=np.random.default_rng(SEED)
    conf=json.loads((OUT/'logs'/'run_config.json').read_text())
    proto=[json.loads(s) for s in (OUT/'logs'/'prototypes.jsonl').read_text().splitlines()]
    results=[]
    for dataset in ('ETTh1','Weather','AQShunyi'):
        for scenario in ('C1','C2'):
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            d=load(dataset,scenario,device)
            n=len(d['columns']); width=conf['args']['width']
            base=Backbone(n,width).to(device)
            base.load_state_dict(torch.load(OUT/'cache'/f'{dataset}_{scenario}_S3_Base.pt',map_location=device,weights_only=True))
            center=next(r['centers'] for r in proto if r['dataset']==dataset and r['scenario']==scenario)
            torch.manual_seed(SEED)
            initial=Online(base,torch.tensor(center,device=device),n,width)
            t=int(rng.integers(d['val_end']+200,len(d['obs'])-96))
            baseline,feat,u=initial.encode(d['obs'][:t],d['mask'][:t],[t],t)
            with torch.no_grad():
                assert torch.equal(baseline,baseline+initial.cal(feat,u))
            changed=d['obs'].clone(); changed[t:]=99999+torch.randn_like(changed[t:])
            mm=d['mask'].clone(); mm[t:]=~mm[t:]
            a,b=copy.deepcopy(initial),copy.deepcopy(initial)
            for s in (t-96,t-48,t):
                ya,_=a.step(d['obs'][:s],d['mask'][:s],s,update=True)
                yb,_=b.step(changed[:s],mm[:s],s,update=True)
            assert torch.equal(ya.contiguous().view(torch.uint8),yb.contiguous().view(torch.uint8))
            assert float((ya-yb).abs().max())==0.0
            assert all(torch.equal(p,q) for p,q in zip(a.cal.parameters(),b.cal.parameters()))
            if scenario=='C2':
                for origin in range(d['val_end'],len(d['obs'])-96+1,96):
                    assert not bool(d['mask'][origin-48:origin,d['outage']].any())
            results.append(dict(dataset=dataset,scenario=scenario,origin=t,
                                trained_backbone=True,output_max_abs_difference=0.0,
                                online_parameters_bitwise_equal=True,zero_init_equals_base=True,updates=a.updates))
    metrics=pd.read_csv(OUT/'tables'/'metrics.csv')
    trace=pd.read_csv(OUT/'tables'/'rolling_errors.csv')
    for r in metrics.itertuples():
        rows=trace.query('dataset==@r.dataset and scenario==@r.scenario and model==@r.model')
        assert np.isclose(r.mse,rows.squared_error.sum()/rows['count'].sum(),rtol=1e-12)
        assert np.isclose(r.mae,rows.absolute_error.sum()/rows['count'].sum(),rtol=1e-12)
    (OUT/'logs'/'trained_causality.json').write_text(json.dumps(dict(passed=True,cells=results,metric_reaggregation=True),indent=2))
    print('PASS: all six trained real-data cells bitwise causal; 36 metric rows reaggregate exactly')

if __name__=='__main__': main()
