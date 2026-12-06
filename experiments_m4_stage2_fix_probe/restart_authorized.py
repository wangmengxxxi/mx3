"""One user-authorized engineering restart of the pre-test Dense diagnostic failure."""
import sys,json,time,shutil,subprocess
sys.dont_write_bytecode=True
from registry import *
TAG='Weather__O2__H96__seed2021__M4_Dense_Exact'
def main():
    runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'))
    assert sum(v=='complete' for v in runtime['states'].values())==23
    assert runtime['states'][TAG]=='failed' and not (OUT/'registry'/f'{TAG}.test.json').exists()
    archive=OUT/'audit/failed_attempt_1';archive.mkdir(exist_ok=False)
    authorization=dict(task=TAG,user_answer='允许该任务一次工程重启',reason='diagnostic-only AttributeError before Stage2 and before test',maximum_restarts=1,training_protocol_unchanged=True,test_passes_before_restart=0)
    write_json(archive/'authorization.json',authorization)
    for p in [OUT/'registry'/f'{TAG}.train.json',OUT/'audit'/f'{TAG}.failure.json',OUT/f'{TAG}.log']:
        p.replace(archive/p.name)
    ep=OUT/'epochs.jsonl';shutil.copyfile(ep,archive/'epochs_before_restart.jsonl')
    lines=ep.read_text(encoding='utf-8').splitlines();retained=[line for line in lines if json.loads(line)['key']!=TAG]
    failed=[line for line in lines if json.loads(line)['key']==TAG]
    assert [json.loads(line)['epoch'] for line in failed]==[0,1,2,3,4]
    (archive/'failed_task_epochs.jsonl').write_text('\n'.join(failed)+'\n',encoding='utf-8')
    ep.write_text('\n'.join(retained)+'\n',encoding='utf-8')
    start=time.time()
    with (OUT/f'{TAG}.log').open('x',encoding='utf-8') as log:
        p=subprocess.run([sys.executable,'-B',str(HERE/'run_experiment.py'),'--worker',TAG],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
    runtime['states'][TAG]='complete' if p.returncode==0 else 'failed'
    runtime.update(complete=all(v=='complete' for v in runtime['states'].values()),execution_seconds=runtime['execution_seconds']+time.time()-start,authorized_engineering_restarts=1,total_training_attempts=25,successful_training_tasks=sum(v=='complete' for v in runtime['states'].values()))
    if p.returncode==0:
        token=OUT/'registry'/f'{TAG}.train.json';record=json.loads(token.read_text(encoding='utf-8'))
        record.update(training_attempts=2,successful_train_count=1,authorized_engineering_restart=True,failed_attempt_archive=str(archive.relative_to(HERE)))
        write_json(token,record)
    intact=integrity();runtime['protected']=intact['unchanged'];write_json(OUT/'runtime.json',runtime)
    write_json(OUT/'progress.json',dict(completed=runtime['successful_training_tasks'],total=24,states=runtime['states'],authorized_engineering_restarts=1))
    assert p.returncode==0 and intact['unchanged']
    print('Authorized engineering restart completed; original failure preserved; only one test pass.')
if __name__=='__main__':main()
