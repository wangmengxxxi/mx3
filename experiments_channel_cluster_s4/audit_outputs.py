"""Post-run consistency checks without reading clean data or running forecasts."""
import hashlib,itertools,json
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
OUT=HERE/'runs_v1'

def read(path):return json.loads(path.read_text(encoding='utf-8'))

def main():
    runtime=read(OUT/'runtime.json');assert runtime['complete']
    metrics=pd.read_csv(OUT/'metrics.csv');selection=pd.read_csv(OUT/'selection.csv')
    ds=['ETTh1','ETTh2','AQShunyi','Weather'];sc=['C1','O1','O2']
    models=['B0','B1','S3_Base','S4_Dense_NoCluster','S4_Cluster_Full']
    assert len(metrics)==len(selection)==60
    assert not metrics.duplicated(['dataset','scenario','model']).any()
    sources=read(OUT/'audit'/'source_hashes_causal_correction.json')
    for file in ['channel_cluster_collab.py','protocol.py','run_experiment.py','test_s4_causality.py']:
        assert hashlib.sha256((HERE/file).read_bytes()).hexdigest()==sources[file],file
    invalidated=0
    for name,scenario in itertools.product(ds,sc):
        meta=read(OUT/'audit'/f'{name}_{scenario}_data.json')
        ledger=read(OUT/'audit'/f'{name}_{scenario}_test_ledger.json')
        assert ledger['status']=='complete' and ledger['valid_test_passes']==1
        invalidated+=ledger['invalidated_test_passes']
        audit=read(OUT/'audit'/f'{name}_{scenario}_trained_causality.json')
        for kind in models:
            a=audit[kind]
            assert a['forecast_max_error']==a['input_max_error']==a['repeat_prediction_max_error']==0
            assert a['loo_max_error']<=1e-6
            assert audit['cross_origin_isolation'][kind]['other_origins_max_error']==0
            f=pd.read_csv(OUT/'scores'/f'{name}_{scenario}_{kind}.csv')
            stride=4 if name=='Weather' else 2
            expected=np.arange(meta['val_end'],meta['length']-96+1,stride)
            assert np.array_equal(f.origin.values,expected)
            row=metrics[(metrics.dataset==name)&(metrics.scenario==scenario)&(metrics.model==kind)].iloc[0]
            assert abs(row.mse-f.se.sum()/f['count'].sum())<1e-10
            assert abs(row.mae-f.ae.sum()/f['count'].sum())<1e-10
            chosen=selection[(selection.dataset==name)&(selection.scenario==scenario)&(selection.model==kind)].iloc[0]
            assert 1<=chosen.best_epoch<=chosen.epochs<=15
    assert invalidated==6
    protected=read(OUT/'audit'/'protected_integrity.json')
    assert protected['unchanged'] and protected['before']==protected['after']
    correction=read(OUT/'audit'/'protocol_correction.json')
    for file,digest in correction['selected_checkpoint_hashes'].items():
        assert hashlib.sha256((OUT/'cache'/file).read_bytes()).hexdigest()==digest,file
    assert len(pd.read_csv(OUT/'paired_bootstrap.csv'))==48
    assert len(pd.read_csv(OUT/'outage_fault_metrics.csv'))==40
    assert len(pd.read_csv(OUT/'aggregate_bootstrap.csv'))==12
    verdict=read(OUT/'verdict.json')
    assert verdict['criteria']['literal_single_test_pass'] is False
    assert verdict['verdict'].startswith('B.')
    report=dict(complete=True,scored_models=60,valid_scored_cells=12,
        invalidated_prior_cells=6,literal_single_test_pass=False,
        all_trained_future_and_cross_origin_errors_zero=True,
        locked_checkpoints_unchanged=len(correction['selected_checkpoint_hashes']),
        protected_files_unchanged=protected['files'],core_source_hashes_match=True,
        all_origins_and_point_weighted_metrics_verified=True,
        sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
    (OUT/'audit'/'final_consistency.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
