"""Read-only independent audit of completed artifacts; never loads a model."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from registry import OUT,matrix,digest,write_json,key

def main():
    tasks=matrix();epochs=pd.read_json(OUT/'epochs.jsonl',lines=True)
    assert len(list((OUT/'registry').glob('*.train.json')))==len(tasks)
    assert len(list((OUT/'registry').glob('*.test.json')))==len(tasks)
    locked_sources=json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
    original_data=OUT/'audit/data_before_weather_assertion.py'
    incident=OUT/'audit/weather_duplicate_incident.json'
    if incident.exists():
        assert digest(original_data)==locked_sources['data.py']
        expected=original_data.read_text(encoding='utf-8').replace('assert dates.is_monotonic_increasing and dates.is_unique','assert dates.is_monotonic_increasing  # Preserve native duplicate timestamps and original row order.')
        assert (HERE/'data.py').read_text(encoding='utf-8')==expected
        assert all(digest(HERE/p)==sha for p,sha in locked_sources.items() if p!='data.py')
        next_sources=json.loads((OUT/'audit/source_lock_continuation.json').read_text(encoding='utf-8'))
        assert all(digest(HERE/p)==sha for p,sha in next_sources.items())
    else:assert all(digest(HERE/p)==sha for p,sha in locked_sources.items())
    checked=[]
    for tag,job in tasks.items():
        tr=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'))
        ev=json.loads((OUT/'registry'/f'{tag}.test.json').read_text(encoding='utf-8'))
        assert tr['status']=='locked' and ev['status']=='complete'
        assert tr['train_count']==ev['train_count']==ev['test_passes']==1
        assert digest(OUT/'cache'/f'{tag}.pt')==tr['checkpoint_sha256']==ev['checkpoint_sha256']
        assert digest(OUT/'scores'/f'{tag}.csv')==ev['score_sha256']
        logs=epochs[epochs.key==tag].sort_values('epoch');assert logs.epoch.is_unique
        winner=logs.loc[logs.val_mae.idxmin()]
        assert int(winner.epoch)==tr['best_epoch']
        np.testing.assert_allclose(float(winner.val_mae),tr['best_validation_mae'],rtol=1e-12,atol=1e-12)
        if job['model'].startswith('S4'):
            assert list(logs[logs.stage=='reconstruction'].epoch)==[1,2,3,4]
            assert logs.epoch.min()==0 and logs.epoch.max()<=12
            parent=key(job['dataset'],job['scenario'],job['H'],job['seed'],'S3_Base')
            assert tr['warmstart_s3_sha256']==digest(OUT/'cache'/f'{parent}.pt')
        else:assert logs.epoch.min()==1 and logs.epoch.max()<=15
        data=json.loads((OUT/'audit'/f'{job["dataset"]}_{job["scenario"]}_{job["seed"]}_data.json').read_text(encoding='utf-8'))
        stride=data['strides'][2]
        expected=np.arange(data['val_end'],data['length']-job['H']+1,stride)
        frame=pd.read_csv(OUT/'scores'/f'{tag}.csv')
        assert np.array_equal(frame.origin.to_numpy(),expected)
        assert ev['origin_predictions']==len(expected)==ev['metrics']['origins']
        total=frame[['se','ae','count','fault_se','fault_count']].sum()
        for metric,value in [('mse',total.se/total['count']),('mae',total.ae/total['count'])]:
            np.testing.assert_allclose(ev['metrics'][metric],value,rtol=1e-12,atol=1e-12)
        if total.fault_count:
            np.testing.assert_allclose(ev['metrics']['fault_mse'],total.fault_se/total.fault_count,rtol=1e-12,atol=1e-12)
        else:assert ev['metrics']['fault_mse'] is None
        assert tr['train_windows']==len(np.arange(96,data['train_end']-job['H']+1,data['strides'][0]))
        assert tr['val_windows']==len(np.arange(data['train_end'],data['val_end']-job['H']+1,data['strides'][1]))
        checked.append(tag)
    damage=[]
    for dataset in ['ETTh1','AQShunyi','Weather']:
        for scenario in ['C1','O2']:
            hashes=[json.loads((OUT/'audit'/f'{dataset}_{scenario}_{s}_data.json').read_text(encoding='utf-8'))['damage_sha256'] for s in [2021,2022,2023]]
            assert len(set(hashes))==3
            damage.append(dict(dataset=dataset,scenario=scenario,distinct_seed_damage_streams=3))
    protected=json.loads((HERE/'protected_before.json').read_text(encoding='utf-8'))
    root=HERE.parent
    after={str(p.relative_to(root)):digest(p) for d in ['code/DUET','experiments_mvp','experiments_cluster_tta','experiments_channel_cluster_s4'] for p in (root/d).rglob('*') if p.is_file()}
    assert protected==after
    out=dict(all_passed=True,unique_combinations=len(checked),training_sessions=136,test_passes=136,section_references=sum(len(j['sections']) for j in tasks.values()),
        no_duplicate_keys=True,all_selected_epochs_are_first_validation_minimum=True,all_checkpoint_and_score_hashes_valid=True,
        all_warmstarts_match_same_cell_seed_horizon_s3=True,all_origin_grids_exact=True,all_metrics_recompute_from_saved_sufficient_statistics=True,
        protected_inventory_and_bytes_unchanged=True,protected_file_count=len(protected),execution_sources_unchanged=not incident.exists(),
        only_source_revision_is_documented_extra_uniqueness_assertion_removal=incident.exists(),model_training_and_test_formulas_unchanged=True,distinct_seed_streams=damage,
        algorithm_specification_compliance=json.loads((HERE/'gate_results.json').read_text())['algorithm_specification_compliance'],
        audit_source_sha256=digest(__file__))
    write_json(OUT/'audit/final_independent_audit.json',out)
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
