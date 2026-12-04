"""Read-only final verification, never imports forecasting or loads test labels."""
import hashlib,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;OUT=HERE.parent/'runs_v2';ROOT=HERE.parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def main():
    runtime=read(OUT/'runtime.json');assert runtime['complete'] and runtime['uninterrupted']
    metrics=pd.read_csv(OUT/'metrics.csv');selection=pd.read_csv(OUT/'selection.csv');epochs=pd.read_csv(OUT/'epochs.csv')
    assert len(metrics)==len(selection)==60 and not metrics.duplicated(['dataset','scenario','model']).any()
    sources=read(OUT/'audit'/'source_hashes.json')
    for file,digest in sources.items():assert hashlib.sha256((HERE/file).read_bytes()).hexdigest()==digest,file
    models=['B0','B1','S3_Base','S4_Dense_NoCluster','S4_Cluster_Full']
    ledgers=[]
    for ds,sc in itertools.product(['ETTh1','ETTh2','AQShunyi','Weather'],['C1','O1','O2']):
        meta=read(OUT/'audit'/f'{ds}_{sc}_data.json');ledger=read(OUT/'audit'/f'{ds}_{sc}_test_ledger.json')
        assert ledger['status']=='complete' and ledger['literal_single_test_pass']
        assert ledger['valid_test_passes']==1 and ledger['invalidated_test_passes']==0
        assert ledger['process_id']==runtime['process_id']
        ledgers.append(ledger)
        audit=read(OUT/'audit'/f'{ds}_{sc}_trained_causality.json')
        for kind in models:
            a=audit[kind];assert a['forecast_max_error']==a['input_max_error']==a['repeat_prediction_max_error']==0.
            assert a['loo_max_error']<=1e-6 and a['loo_raw_z_max_error']<=1e-6 and a['observed_fidelity']
            assert audit['cross_origin_isolation'][kind]['other_origins_max_error']==0.
            f=pd.read_csv(OUT/'scores'/f'{ds}_{sc}_{kind}.csv')
            assert len(f)==ledger['origins']==ledger['singleton_forward_calls'][kind]
            assert f.origin.iloc[0]==meta['val_end'] and not f.origin.duplicated().any()
            stride=int(np.diff(f.origin).min());expected=np.arange(meta['val_end'],meta['length']-96+1,stride)
            assert np.array_equal(f.origin.values,expected)
            row=metrics[(metrics.dataset==ds)&(metrics.scenario==sc)&(metrics.model==kind)].iloc[0]
            assert abs(row.mse-f.se.sum()/f['count'].sum())<1e-10
            assert abs(row.mae-f.ae.sum()/f['count'].sum())<1e-10
            s=selection[(selection.dataset==ds)&(selection.scenario==sc)&(selection.model==kind)].iloc[0]
            log=epochs[(epochs.dataset==ds)&(epochs.scenario==sc)&(epochs.model==kind)]
            assert not log.epoch.duplicated().any()
            assert abs(s.best_validation_mae-log.val_mae.min())<1e-12
            assert int(s.best_epoch)==int(log.loc[log.val_mae.idxmin(),'epoch'])
            if kind.startswith('S4'):
                assert log.epoch.min()==0 and 0<=s.best_epoch<=s.epochs<=13
                assert (set(range(1,5))<=set(log.epoch))
                assert s.warmstart_s3_sha256==hashlib.sha256((OUT/'cache'/f'{ds}_{sc}_S3_Base.pt').read_bytes()).hexdigest()
            else:assert 1<=s.best_epoch<=s.epochs<=15
            assert s.selected_sha256==hashlib.sha256((OUT/'cache'/f'{ds}_{sc}_{kind}.pt').read_bytes()).hexdigest()
        if sc=='O2':
            case=read(OUT/'cases'/f'{ds}_O2.json');old=read(HERE.parent/'runs_v1'/'cases'/f'{ds}_O2.json')
            assert (case['origin'],case['channel'],case['name'])==(old['origin'],old['channel'],old['name'])
    protected=read(OUT/'audit'/'protected_integrity.json');assert protected['unchanged'] and protected['before']==protected['after']
    for path,digest in protected['before'].items():assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==digest,path
    preflight=read(OUT/'audit'/'preflight_causality.json');assert preflight['all_passed'] and preflight['checks']==90
    assert len(pd.read_csv(OUT/'paired_bootstrap.csv'))==48
    assert len(pd.read_csv(OUT/'outage_fault_metrics.csv'))==40
    assert len(pd.read_csv(OUT/'aggregate_bootstrap.csv'))==12
    assert read(OUT/'verdict.json')['criteria']['literal_single_test_pass']
    report=dict(complete=True,scored_models=60,valid_scored_cells=12,invalidated_prior_cells=0,literal_single_test_pass=True,
        one_process_uninterrupted=True,process_id=runtime['process_id'],all_trained_future_and_cross_origin_errors_zero=True,
        checkpoint_selection_and_warmstarts_verified=60,protected_files_unchanged=protected['files'],core_source_hashes_match=True,
        all_origins_and_point_weighted_metrics_verified=True,fixed_v1_cases_verified=4,epoch0_included=True)
    (OUT/'audit'/'final_consistency.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
