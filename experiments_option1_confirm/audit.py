"""Verify locked artifacts without any predictive inference."""
import os,sys
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
import json,time,ast
import numpy as np
import pandas as pd
import torch
from registry import HERE,OUT,key,matrix,digest,write_json,source_manifest,integrity,primary_family
from run_experiment import state_digest
def main():
    tasks=matrix();assert len(tasks)==106
    assert source_manifest()==json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
    assert len(list((OUT/'registry').glob('*.train.json')))==len(list((OUT/'registry').glob('*.test.json')))==106
    ep=pd.read_json(OUT/'epochs.jsonl',lines=True);meta={};checks=[];diag=0;reused=0;m1states={}
    for tag,job in tasks.items():
        tr=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'));te=json.loads((OUT/'registry'/f'{tag}.test.json').read_text(encoding='utf-8'))
        assert tr['status']=='locked' and te['status']=='complete';assert tr['train_count']==te['train_count']==te['test_passes']==1
        assert digest(OUT/'cache'/f'{tag}.pt')==tr['checkpoint_sha256']==te['checkpoint_sha256']
        unit=(job['dataset'],job['scenario'],job['seed'])
        if unit not in meta:
            path=HERE/'data_cache'/f'{unit[0]}__{unit[1]}__seed{unit[2]}.json';md=json.loads(path.read_text(encoding='utf-8'))
            assert md['seed']==unit[2];assert digest(path.with_suffix('.pt'))==md['cache_sha256'];meta[unit]=md
        md=meta[unit];expected=np.arange(md['val_end'],md['shape'][0]-96+1,md['strides'][2])
        def verify_scores(directory,result):
            sp=OUT/directory/f'{tag}.csv';cp=OUT/directory/f'{tag}.channels.csv'
            assert digest(sp)==result['score_sha256'] and digest(cp)==result['channel_score_sha256']
            df=pd.read_csv(sp);np.testing.assert_array_equal(df.origin,expected)
            assert result['metrics']['origins']==len(expected)
            for metric,num,den in [('mse','se','count'),('mae','ae','count'),('fault_mse','fault_se','fault_count'),('healthy_mse','healthy_se','healthy_count'),('reconstruction_mse','rec_se','rec_count')]:
                v=df[num].sum()/df[den].sum() if df[den].sum()>0 else None
                if v is None:assert result['metrics'][metric] is None
                else:assert np.isclose(v,result['metrics'][metric],rtol=1e-12,atol=1e-12)
            if unit[1]!='RealBlock':np.testing.assert_array_equal(df.fault_count+df.healthy_count,df['count'])
            else:assert (df.fault_count+df.healthy_count<=df['count']).all()
            return df
        main=verify_scores('scores',te);assert te['origin_predictions']==len(expected)
        rows=ep[ep.key==tag].sort_values('epoch');assert rows.epoch.is_unique
        best=rows.iloc[rows.val_mae.to_numpy().argmin()]
        assert int(best.epoch)==tr['best_epoch'] and best.stage==tr['selected_stage']
        assert np.isclose(best.val_mae,tr['best_validation_mae'],rtol=1e-12,atol=1e-12)
        if tr['warmstart_m1_sha256']:
            m1tag=key(*unit,'M1_Ch3_Clip');p=OUT/'cache'/f'{m1tag}.pt';assert tr['warmstart_m1_sha256']==digest(p)
            assert tr['initial_base_sha256']==tr['stage1_base_sha256']
            if m1tag not in m1states:
                state=torch.load(p,map_location='cpu',weights_only=True)
                m1states[m1tag]=state_digest({k[5:]:v for k,v in state.items() if k.startswith('base.')})
            assert tr['initial_base_sha256']==m1states[m1tag]
            assert rows[rows.stage=='Stage1'].epoch.tolist()==[1,2,3,4]
        if job['diagnostic']:
            diag+=1;dp=OUT/'cache'/f'{tag}.epoch4.pt';assert digest(dp)==tr['diagnostic_checkpoint_sha256']==te['diagnostic_checkpoint_sha256']
            state=torch.load(dp,map_location='cpu',weights_only=True);assert state_digest(state)==tr['diagnostic_state_sha256']
            assert state_digest({k[5:]:v for k,v in state.items() if k.startswith('base.')})==tr['initial_base_sha256']
            diagnostic=verify_scores('diagnostics',te['diagnostic_result'])
            if te['diagnostic_reuses_main']:
                reused+=1;assert tr['main_state_sha256']==tr['diagnostic_state_sha256'];assert te['diagnostic_origin_predictions']==0
                np.testing.assert_array_equal(main.to_numpy(),diagnostic.to_numpy())
            else:assert te['diagnostic_origin_predictions']==len(expected)
        checks.append(dict(key=tag,completed=True,checkpoint_hash=True,all_origins=True,validation_selection=True,warmstart_verified=True))
    assert diag==34
    assert not list((OUT/'audit').glob('*.failure.json'))
    for d,s in {(u[0],u[1]) for u in meta}:
        seeds=[meta[(d,s,z)]['damage_sha256'] for z in [2021,2022,2023] if (d,s,z) in meta]
        assert len(seeds)==len(set(seeds))
        p=OUT/'audit'/f'{d}__{s}.bootstrap_indices.npz';idx=np.load(p)
        assert idx['indices'].shape[0]==10000
    # Read cached RealBlock evidence to verify original valid readings and split isolation.
    real=HERE/'data_cache/AQBeijing_Heldout66__RealBlock__seed2021.pt'
    data=torch.load(real,map_location='cpu',weights_only=False);ve=data['val_end']
    assert not data['blocked'][:ve].any();np.testing.assert_array_equal(data['mask'][:ve],data['native'][:ve])
    np.testing.assert_array_equal(data['obs'][data['mask']],data['clean'][data['mask']])
    for p in (OUT/'memberships').glob('*M4_Cluster_Hard.csv'):
        df=pd.read_csv(p,index_col=0);assert ((df.iloc[:,:-1].to_numpy()!=0).sum(1)==1).all()
    primary=pd.read_csv(OUT/'primary_tests.csv');assert len(primary)==len(primary_family())==15
    assert (primary.valid_replicates==10000).all()
    ordered=primary.sort_values('p',kind='stable');corrected=np.minimum(1,np.maximum.accumulate(ordered.p.to_numpy()*(15-np.arange(15))))
    np.testing.assert_allclose(ordered.p_holm,corrected,rtol=1e-12,atol=1e-12)
    intact=integrity();assert intact['unchanged']
    outcome=dict(all_passed=True,unique_trains=106,unique_tests=106,diagnostic_checkpoints=diag,diagnostic_reused_predictions=reused,
        formal_retries=0,skips=0,protected_files=intact['files'],source_lock_unchanged=True,seed_damage_distinct=True,
        all_origins_verified=True,all_hashes_verified=True,all_validation_selection_verified=True,pure_M1_warmstarts_verified=True,
        stage1_base_frozen=True,realblock_no_training_corruption=True,primary_family=15,bootstrap=10000,holm_recomputed=True,checks=checks)
    write_json(OUT/'audit/final_verification.json',outcome)
    runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'));runtime['final_total_wall_seconds']=time.time()-json.loads((HERE/'session.json').read_text(encoding='utf-8'))['start_unix'];write_json(OUT/'runtime.json',runtime)
    report=HERE/'方案一_全链路定稿确认报告.md';text=report.read_text(encoding='utf-8')
    marker='\n\n## 最终独立核验'
    text=text.split(marker)[0]+marker+f'\n\n106组训练/测试账本、34个固定第4轮诊断全部核验通过，其中{reused}条诊断复用相同主预测。0次正式重试，0个跳过；{intact["files"]}个保护文件无变更。全部起点、误差分子分母、验证选点、纯M1权重来源、Stage1主干冻结、种子损坏差异、RealBlock训练无污染及15项Holm复算均通过。\n\n正式执行 {runtime["execution_seconds"]/60:.2f} 分钟；含实现、门禁、冒烟、分析和终审总墙钟 {runtime["final_total_wall_seconds"]/60:.2f} 分钟。\n'
    report.write_text(text,encoding='utf-8')
    ra=json.loads((OUT/'report_audit.json').read_text(encoding='utf-8'));ra.update(final_verified=True,report_sha256=digest(report),verification_sha256=digest(OUT/'audit/final_verification.json'));write_json(OUT/'report_audit.json',ra)
    print('FINAL_AUDIT_PASSED',106,34,'wall_minutes',runtime['final_total_wall_seconds']/60,flush=True)
if __name__=='__main__':main()
