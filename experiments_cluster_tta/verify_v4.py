"""Post-run unscored mutation, preserved cache and raw-metric verification."""
import copy
import json
import numpy as np
import pandas as pd
import torch
from core import SEED
from core_v4 import OnlineV4,causal_step
from run_v4_drift import OUT,CELLS,model,load_v4,sha

def byte_equal(a,b):return torch.equal(a.detach().contiguous().view(torch.uint8),b.detach().contiguous().view(torch.uint8))

def main():
    torch.set_num_threads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    conf=json.loads((OUT/'logs'/'run_config.json').read_text())
    lock=json.loads((OUT/'logs'/'selection_lock.json').read_text())
    protos=[json.loads(s) for s in (OUT/'logs'/'prototypes.jsonl').read_text().splitlines()]
    assert 'completed_utc' in conf and len(conf['weight_sha256'])==24
    assert all(sha(OUT/'cache'/name)==digest for name,digest in conf['weight_sha256'].items())
    assert all(sha(OUT.parent/name)==digest for name,digest in conf['source_sha256'].items())
    results=[];drift=[]
    for dataset,scenario in CELLS:
        d=load_v4(dataset,scenario,device);n=len(d['columns']);t=d['val_end']+360
        b=model(dataset,scenario,'S3_Base',n,device)
        info=next(r for r in protos if r['dataset']==dataset and r['scenario']==scenario)
        centers=torch.tensor(info['centers'],device=device)
        choice=next(r for r in lock['selections'] if r['dataset']==dataset and r['scenario']==scenario and r['model']=='TTA_Cluster_Full')
        torch.manual_seed(SEED);initial=OnlineV4(512,n,centers,info['tau_new'],'TTA_Cluster_Full',choice['lr'],choice['anchor'])
        a,z=copy.deepcopy(initial),copy.deepcopy(initial)
        changed=d['obs'].clone();changed[t:]=99999
        mm=d['mask'].clone();mm[t:]=~mm[t:]
        for now in (t-48,t-24,t):
            p,u=causal_step(a,b,d['obs'][:now],d['mask'][:now],now)
            q,v=causal_step(z,b,changed[:now],mm[:now],now)
            assert byte_equal(p,q) and float((p-q).abs().max())==0
            assert byte_equal(u,v) and byte_equal(a.cal.router.centers,z.cal.router.centers)
            assert byte_equal(a.cal.router.initialized,z.cal.router.initialized)
            assert all(byte_equal(p,q) for p,q in zip(a.cal.parameters(),z.cal.parameters()))
        assert all(p.grad is None for p in b.parameters())
        results.append(dict(dataset=dataset,scenario=scenario,t=t,max_abs_error=0.0,
            prediction_routes_centers_parameters_byte_equal=True,reserved_slots_active=int(a.cal.router.initialized.sum())-3))
        if scenario=='C1':
            dates=d['dates'];months=dates.dt.month.to_numpy()
            bmonths=[6,7,8] if dataset=='Weather' else ([11,12,1,2] if dataset=='AQShunyi' else [12,1,2])
            amonths=[10,11] if dataset=='Weather' else ([4,5,6,7,8] if dataset=='AQShunyi' else [6,7,8,9])
            for label,idx in [('train',np.arange(len(dates))<d['train_end']),
                              ('Phase-B',(np.arange(len(dates))>=d['val_end'])&np.isin(months,bmonths)),
                              ('Phase-A-Return',(np.arange(len(dates))>=d['val_end'])&np.isin(months,amonths))]:
                values=d['clean'][torch.tensor(idx,device=device)]
                mean=torch.nanmean(values,0);std=(torch.nanmean((values-mean).square(),0)).sqrt()
                drift.append(dict(dataset=dataset,phase=label,rows=len(values),
                    channel_mean=mean.cpu().tolist(),channel_std=std.cpu().tolist(),
                    rms_standardized_level=float(mean.square().mean().sqrt())))
    (OUT/'logs'/'trained_causality.json').write_text(json.dumps(dict(passed=True,cells=results,
        scored_test_reruns=0,all_24_weights_unchanged=True),indent=2))
    (OUT/'logs'/'natural_drift_statistics.json').write_text(json.dumps(drift,indent=2))
    metrics=pd.read_csv(OUT/'tables'/'metrics.csv');curves=pd.read_csv(OUT/'tables'/'rolling_errors.csv')
    assert len(metrics)==48
    for r in metrics.itertuples():
        trace=curves.query('dataset==@r.dataset and scenario==@r.scenario and model==@r.model')
        assert np.isclose(r.mse,trace.squared_error.sum()/trace['count'].sum(),rtol=1e-12)
        assert np.isclose(r.mae,trace.absolute_error.sum()/trace['count'].sum(),rtol=1e-12)
        assert r.scored_origins==len(trace)
    print('PASS 8 trained-cell causal mutations, 48 metric reaggregations, 24 frozen weight hashes')

if __name__=='__main__':main()
