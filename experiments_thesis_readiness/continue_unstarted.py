"""One-use continuation after Weather's extra uniqueness assertion failed.

All existing 71 training/test keys must be complete and are read-only.
No started or incomplete key can ever be retried by this entry point.
"""
import os,sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
sys.dont_write_bytecode=True
import json,time,traceback
import numpy as np
import pandas as pd
import torch
from registry import HERE,OUT,matrix,digest,write_json
from run_experiment import setup,integrity,load_dataset,causal_stream,train,evaluate_once

def main():
    setup();tasks=matrix();rows=[]
    old=json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
    saved=OUT/'audit/data_before_weather_assertion.py'
    assert digest(saved)==old['data.py']
    before=saved.read_text(encoding='utf-8');after=(HERE/'data.py').read_text(encoding='utf-8')
    assert after==before.replace('assert dates.is_monotonic_increasing and dates.is_unique','assert dates.is_monotonic_increasing  # Preserve native duplicate timestamps and original row order.')
    assert all(digest(HERE/p)==sha for p,sha in old.items() if p!='data.py')
    for tag,job in tasks.items():
        tr=OUT/'registry'/f'{tag}.train.json';ev=OUT/'registry'/f'{tag}.test.json'
        if tr.exists() or ev.exists():
            assert tr.exists() and ev.exists(),'An incomplete key cannot be retried'
            a=json.loads(tr.read_text(encoding='utf-8'));b=json.loads(ev.read_text(encoding='utf-8'))
            assert a['status']=='locked' and b['status']=='complete'
            assert a['train_count']==b['train_count']==b['test_passes']==1
            assert digest(OUT/'scores'/f'{tag}.csv')==b['score_sha256']
            rows.append(b['metrics'])
    assert len(rows)==71,'This continuation is exclusively for the observed pre-Weather interruption'
    with (OUT/'continuation_token.json').open('x',encoding='utf-8') as f:
        json.dump(dict(existing_complete=71,unstarted=65,reason='Weather has one native duplicate timestamp; monotone row order is retained',pid=os.getpid()),f,indent=2)
    sources={p.name:digest(p) for p in HERE.glob('*.py')};write_json(OUT/'audit/source_lock_continuation.json',sources)
    incident=dict(status='resolved_without_retraining_or_reevaluation',completed_before=71,unstarted_after=65,
        dataset='Weather',native_rows=52696,duplicate_timestamp='2020-05-12 06:00:00',zero_based_rows=[19043,19044],
        monotonic_nondecreasing=True,backward_steps=0,duplicate_count=1,raw_data_modified=False,rows_dropped=0,rows_sorted=False,
        correction='Remove extra uniqueness assertion only; retain monotonic assertion and original row-index time protocol',
        algorithm_hyperparameters_training_or_test_code_changed=False,original_data_source_sha256=old['data.py'],corrected_data_source_sha256=digest(HERE/'data.py'))
    write_json(OUT/'audit/weather_duplicate_incident.json',incident)
    prior_failure=json.loads((OUT/'failure.json').read_text(encoding='utf-8'))
    start=time.perf_counter();wall_start=(OUT/'environment.json').stat().st_mtime
    done={r['key'] for r in rows};remaining={k:j for k,j in tasks.items() if k not in done}
    assert len(remaining)==65
    try:
        units=list(dict.fromkeys((j['dataset'],j['scenario'],j['seed']) for j in remaining.values()))
        for dataset,scenario,seed in units:
            data=load_dataset(dataset,scenario,seed)
            write_json(OUT/'audit'/f'{dataset}_{scenario}_{seed}_data.json',data['metadata'])
            d={k:torch.tensor(data[k],device='cuda') for k in ['obs','ffill','repair','eff','gap','slow_mu','slow_scale']}
            clean=data['clean'][:data['train_end']]
            d['teacher']=torch.tensor(causal_stream(np.nan_to_num(clean),np.isfinite(clean))[0],device='cuda')
            d['labels']=torch.tensor(data['clean'][:data['val_end']],device='cuda')
            jobs=[(k,j) for k,j in remaining.items() if (j['dataset'],j['scenario'],j['seed'])==(dataset,scenario,seed)]
            jobs.sort(key=lambda item:(item[1]['H'],item[1]['model'].startswith('S4')))
            for tag,job in jobs:
                assert sources=={p.name:digest(p) for p in HERE.glob('*.py')}
                assert tag not in done
                model=train(job,data,d,tag)
                rows.append(evaluate_once(model,job,data,d,tag));done.add(tag)
                pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
                del model;torch.cuda.empty_cache()
                write_json(OUT/'progress.json',dict(completed=len(rows),total=136,elapsed_seconds=time.time()-wall_start,last_key=tag,continuation=True))
            del data,d;torch.cuda.empty_cache()
        write_json(OUT/'audit/protected_final.json',integrity())
        write_json(OUT/'runtime.json',dict(complete=True,unique_combinations=136,elapsed_seconds=time.time()-wall_start,
            active_process_seconds=prior_failure['elapsed_seconds']+time.perf_counter()-start,
            interrupted_once_before_any_weather_training=True,training_retries=0,test_retries=0,algorithm_specification_compliance=True))
    except Exception:
        write_json(OUT/'continuation_failure.json',dict(traceback=traceback.format_exc(),completed=len(rows)));raise
    finally:
        from export_report import main as report
        report()

if __name__=='__main__':main()
