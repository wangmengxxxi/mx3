"""Post-run consistency audit; never evaluates or trains a model."""
import os,sys
sys.dont_write_bytecode=True
import json,ast
import pandas as pd
import torch
from registry import *
from run_experiment import state_digest
def main():
    tasks=matrix();assert len(list((OUT/'registry').glob('*.train.json')))==24
    assert len(list((OUT/'registry').glob('*.test.json')))==24
    assert not list((OUT/'audit').glob('*.failure.json'))
    archive=OUT/'audit/failed_attempt_1'
    assert len(list(archive.glob('*.train.json')))==1 and len(list(archive.glob('*.failure.json')))==1
    assert not list(archive.glob('*.test.json'))
    assert source_manifest()==json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
    epochs=pd.read_json(OUT/'epochs.jsonl',lines=True);rows=[]
    for tag,j in tasks.items():
        tr=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'));te=json.loads((OUT/'registry'/f'{tag}.test.json').read_text(encoding='utf-8'))
        assert tr['status']=='locked' and te['status']=='complete' and tr['train_count']==te['test_passes']==1
        cp=OUT/'cache'/f'{tag}.pt';assert digest(cp)==tr['checkpoint_sha256']==te['checkpoint_sha256']
        for suffix,h in [('.csv',te['score_sha256']),('.channels.csv',te['channel_score_sha256'])]:assert digest(OUT/'scores'/f'{tag}{suffix}')==h
        e=epochs[epochs.key==tag];assert not e.epoch.duplicated().any()
        best=e.sort_values('epoch').sort_values('val_mae',kind='stable').iloc[0]
        assert best.epoch==tr['best_epoch'] and abs(best.val_mae-tr['best_validation_mae'])<1e-12
        if j['model'].startswith('M4'):
            assert list(e[e.stage=='Stage1'].epoch)==[1,2,3,4]
            assert list(e.epoch)==list(range(tr['epochs']+1)) and 7<=tr['epochs']<=12
            s1=e[e.stage=='Stage1'].sort_values('val_mae',kind='stable').iloc[0]
            assert s1.epoch==tr['stage1_best_epoch']
            for lr in e[e.stage=='Stage2'].lr_groups:assert lr==[5e-5,2e-4,1e-4]
            assert tr['initial_base_sha256']==tr['stage1_base_sha256']
            assert tr['stage2_restored_state_sha256']==tr['diagnostic_state_sha256']
            directory,prior,_=locked_source((j['dataset'],j['scenario'],j['seed']),'M2_Ch3_SlowBase')
            pp=directory/'cache'/f'{key(j["dataset"],j["scenario"],j["seed"],"M2_Ch3_SlowBase")}.pt'
            state=torch.load(pp,map_location='cpu',weights_only=True)
            assert state_digest({k[5:]:v for k,v in state.items() if k.startswith('base.')})==tr['initial_base_sha256']
            assert tr['warmstart_m2_sha256']==prior['checkpoint_sha256']
            dp=OUT/'cache'/f'{tag}.stage1_best.pt';assert digest(dp)==tr['diagnostic_checkpoint_sha256']
            assert digest(OUT/'diagnostics'/f'{tag}.csv')==te['diagnostic_result']['score_sha256']
            # Same byte-identical model code; compare measured parameter totals to old ledger for that dataset.
            ref_tag=key(j['dataset'],j['scenario'],2021,j['model'])
            old=json.loads((BASE/'runs/registry'/f'{ref_tag}.train.json').read_text(encoding='utf-8'))
            for name in ['total_relation_parameters','relation_breakdown','collaborator_parameters','total_model_parameters']:assert tr[name]==old[name]
        attempts=tr.get('training_attempts',1)
        rows.append(dict(key=tag,single_train=attempts==1,training_attempts=attempts,authorized_engineering_restart=tr.get('authorized_engineering_restart',False),single_test=True,sha256_verified=True,validation_selection_verified=True))
    # Check the original prerequisite trainer/evaluator are literally unchanged.
    assert digest(HERE/'legacy_runner.py')==digest(BASE/'run_experiment.py')
    protected=integrity();assert protected['unchanged']
    write_json(OUT/'audit/final_checks.json',dict(all_passed=True,unique_tasks=24,successful_task_tokens=48,archived_failed_train_tokens=1,total_training_attempts=25,authorized_engineering_restarts=1,test_passes=24,source_lock_verified=True,protected=protected,tasks=rows))
    print('PASS: 24 unique jobs; 25 train attempts (1 authorized engineering restart); 24 tests; all hashes, validation selection, M2 inheritance, Stage1 restore and parameter parity verified')
if __name__=='__main__':main()
