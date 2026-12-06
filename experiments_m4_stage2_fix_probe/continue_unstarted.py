"""Continue only tasks with no train/test/failure token after a diagnostic-only fix."""
import os,sys,json,time,subprocess
sys.dont_write_bytecode=True
from registry import *
def main():
    oldlock=OUT/'audit/source_lock.json';original=OUT/'audit/source_lock.original.json'
    assert not original.exists()
    before=json.loads(oldlock.read_text(encoding='utf-8'));now=source_manifest()
    assert [k for k in now if now[k]!=before[k]]==['run_experiment.py']
    write_json(original,before)
    write_json(OUT/'audit/diagnostic_amendment.json',dict(reason='Dense inherits a memberships method but has no E/P. Route diagnostics must test for E, not method existence.',changed_training_equations=False,changed_hyperparameters=False,failed_task='Weather__O2__H96__seed2021__M4_Dense_Exact',failed_before_stage2=True,failed_before_test=True,old_source_sha256=before['run_experiment.py'],new_source_sha256=now['run_experiment.py']))
    write_json(oldlock,now)
    # Exact diagnostic condition now excludes Dense and includes both cluster variants.
    from models import ForecastModel,correlation_init
    import numpy as np
    emb,corr=correlation_init(np.random.default_rng(9).normal(size=(200,21)),2021)
    for kind in ['M4_Dense_Exact','M4_Cluster_Hard','M4_Cluster_Full']:
        m=ForecastModel(21,kind,emb,corr,2021)
        assert hasattr(m.collab,'E')==(kind!='M4_Dense_Exact')
        if hasattr(m.collab,'E'):assert m.collab.memberships().shape==(21,m.collab.k)
    previous=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'));write_json(OUT/'runtime_interrupted.json',previous)
    states=dict(previous['states']);start=time.time()
    try:
        for tag,j in matrix().items():
            if any((OUT/'registry'/f'{tag}.{p}.json').exists() for p in ['train','test']):continue
            assert not (OUT/'audit'/f'{tag}.failure.json').exists()
            print('START_UNTOUCHED',tag,flush=True)
            with (OUT/f'{tag}.log').open('x',encoding='utf-8') as log:
                p=subprocess.run([sys.executable,'-B',str(HERE/'run_experiment.py'),'--worker',tag],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
            states[tag]='complete' if p.returncode==0 else 'failed'
            write_json(OUT/'progress.json',dict(completed=sum(v=='complete' for v in states.values()),total=24,last_key=tag,elapsed_seconds=previous['execution_seconds']+time.time()-start,states=states))
            print('FINISH',tag,states[tag],flush=True)
            if p.returncode:raise RuntimeError('No retry: '+tag)
    finally:
        intact=integrity()
        write_json(OUT/'runtime.json',dict(complete=len(states)==24 and all(v=='complete' for v in states.values()),execution_seconds=previous['execution_seconds']+time.time()-start,states=states,protected=intact['unchanged']))
if __name__=='__main__':main()
