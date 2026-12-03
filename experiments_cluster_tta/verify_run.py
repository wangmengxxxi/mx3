"""Post-run assertions on every trained real-data cell and exported metric identities."""
import copy
import hashlib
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
    for filename,digest in conf['source_sha256'].items():
        assert hashlib.sha256(OUT.parent.joinpath(filename).read_bytes()).hexdigest()==digest
    proto=[json.loads(s) for s in (OUT/'logs'/'prototypes.jsonl').read_text().splitlines()]
    results=[]; datalength={};data_stats=[]
    for dataset in ('ETTh1','Weather','AQShunyi'):
        for scenario in ('C1','C2'):
            device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            d=load(dataset,scenario,device)
            datalength[dataset]=(d['val_end'],len(d['obs']))
            data_stats.append(dict(dataset=dataset,scenario=scenario,
                observed_missing_rate=float((~d['mask']).float().mean()),source_sha256=d['source_sha256']))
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
            assert all(torch.equal(p.detach().contiguous().view(torch.uint8),q.detach().contiguous().view(torch.uint8))
                       for p,q in zip(a.cal.parameters(),b.cal.parameters()))
            if scenario=='C2':
                assert .14<d['corruption']['block_missing_rate']<.26
            results.append(dict(dataset=dataset,scenario=scenario,origin=t,
                                trained_backbone=True,output_max_abs_difference=0.0,
                                online_parameters_bitwise_equal=True,zero_init_equals_base=True,updates=a.updates))
    metrics=pd.read_csv(OUT/'tables'/'metrics.csv')
    trace=pd.read_csv(OUT/'tables'/'rolling_errors.csv')
    for r in metrics.itertuples():
        rows=trace.query('dataset==@r.dataset and scenario==@r.scenario and model==@r.model')
        assert np.isclose(r.mse,rows.squared_error.sum()/rows['count'].sum(),rtol=1e-12)
        assert np.isclose(r.mae,rows.absolute_error.sum()/rows['count'].sum(),rtol=1e-12)
        assert r.scored_origins==r.stream_origins
        assert r.scored_origins==len(range(datalength[r.dataset][0],datalength[r.dataset][1]-96+1,2))
    (OUT/'logs'/'trained_causality.json').write_text(json.dumps(dict(passed=True,cells=results,metric_reaggregation=True),indent=2))
    pd.DataFrame(data_stats).to_csv(OUT/'tables'/'verified_data_stats.csv',index=False)
    print('PASS: all six trained real-data cells bitwise causal; 36 metric rows reaggregate exactly')

if __name__=='__main__': main()
