"""Final artifact verification: no predictive inference or historical mutation."""
import os,sys
os.environ['PYTHONDONTWRITEBYTECODE']='1';sys.dont_write_bytecode=True
import json,time,hashlib
import numpy as np
import pandas as pd
import torch
from registry import HERE,OUT,BASE,CANDIDATE,HARD,CAPACITY,matrix,key,digest,source_manifest,integrity,write_json
from run_experiment import state_digest

def main():
    for name,sha in json.loads((OUT/'audit/protocol_lock.json').read_text(encoding='utf-8')).items():assert digest(OUT/name)==sha
    assert source_manifest()==json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
    assert len(list((OUT/'registry').glob('*.train.json')))==len(list((OUT/'registry').glob('*.test.json')))==25
    assert not list((OUT/'audit').glob('*.failure.json'))
    ep=pd.read_json(OUT/'epochs.jsonl',lines=True);checks=[];reused=0
    for tag,job in matrix().items():
        tr=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'));te=json.loads((OUT/'registry'/f'{tag}.test.json').read_text(encoding='utf-8'))
        assert tr['status']=='locked' and te['status']=='complete' and tr['train_count']==te['test_passes']==1
        cell=(job['dataset'],job['scenario'],job['seed']);oldtag=key(*cell,'M4_Cluster_Hard' if job['model']==HARD else 'M4_Cluster_Full');m1tag=key(*cell,'M1_Ch3_Clip')
        old=json.loads((BASE/'runs/registry'/f'{oldtag}.train.json').read_text(encoding='utf-8'))
        for col in ['train_windows','val_windows','warmstart_m1_sha256']:
            assert tr[col]==old[col],(tag,col)
        for col in ['total_relation_parameters','collaborator_parameters','total_model_parameters']:assert tr[col]==old[col]+tr['added_loading_parameters']
        m1=BASE/'runs/cache'/f'{m1tag}.pt';assert digest(m1)==tr['warmstart_m1_sha256']
        st=torch.load(m1,map_location='cpu',weights_only=True);m1base=state_digest({k[5:]:v for k,v in st.items() if k.startswith('base.')})
        assert m1base==tr['initial_base_sha256']==tr['stage1_base_sha256']
        initial=OUT/'initialization'/f'{tag}.json';assert digest(initial)==tr['initialization_sha256']
        ini=json.loads(initial.read_text(encoding='utf-8'));assert ini['all_trainable_state_equal'] and ini['rng_unchanged']
        cache=BASE/'data_cache'/f'{cell[0]}__{cell[1]}__seed{cell[2]}.pt'
        meta=json.loads(cache.with_suffix('.json').read_text(encoding='utf-8'));assert digest(cache)==meta['cache_sha256']
        data=torch.load(cache,map_location='cpu',weights_only=False)
        from run_experiment import seed_all,make_model
        seed_all(job['seed']);initial_model=make_model(job,data)
        np.testing.assert_array_equal(initial_model.collab.P.detach().cpu().numpy(),np.array(ini['prototypes'],dtype=np.float32))
        np.testing.assert_array_equal(initial_model.collab.loading_q.detach().cpu().numpy(),np.array(ini['loading_q'],dtype=np.float32))
        del initial_model;torch.cuda.empty_cache()
        expected=np.arange(meta['val_end'],meta['shape'][0]-96+1,meta['strides'][2])
        variants=[('main','scores',te,OUT/'cache'/f'{tag}.pt')]
        if job['diagnostic']:variants.append(('epoch4','diagnostics',te['diagnostic_result'],OUT/'cache'/f'{tag}.epoch4.pt'))
        for variant,directory,metric_result,checkpoint in variants:
            assert digest(checkpoint)==tr['checkpoint_sha256' if variant=='main' else 'diagnostic_checkpoint_sha256']
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            assert state_digest(state)==tr['main_state_sha256' if variant=='main' else 'diagnostic_state_sha256']
            if variant=='epoch4':assert state_digest({k[5:]:v for k,v in state.items() if k.startswith('base.')})==m1base
            score=OUT/directory/f'{tag}.csv';assert digest(score)==metric_result['score_sha256']
            assert digest(OUT/directory/f'{tag}.channels.csv')==metric_result['channel_score_sha256']
            df=pd.read_csv(score);np.testing.assert_array_equal(df.origin,expected)
            olddf=pd.read_csv(BASE/'runs'/directory/f'{oldtag}.csv')
            for col in ['origin','count','fault_count','healthy_count','rec_count']:np.testing.assert_array_equal(df[col],olddf[col])
            for metric,num,den in [('mse','se','count'),('mae','ae','count'),('fault_mse','fault_se','fault_count'),('healthy_mse','healthy_se','healthy_count'),('reconstruction_mse','rec_se','rec_count')]:
                v=df[num].sum()/df[den].sum() if df[den].sum()>0 else None
                if v is None:assert metric_result['metrics'][metric] is None
                else:assert np.isclose(v,metric_result['metrics'][metric],rtol=1e-12,atol=1e-12)
        rows=ep[ep.key==tag].sort_values('epoch');best=rows.iloc[rows.val_mae.to_numpy().argmin()]
        assert rows.epoch.is_unique and rows[rows.stage=='Stage1'].epoch.tolist()==[1,2,3,4]
        assert int(best.epoch)==tr['best_epoch'] and best.stage==tr['selected_stage'] and np.isclose(best.val_mae,tr['best_validation_mae'],rtol=1e-12)
        assert te['origin_predictions']==len(expected)
        if te['diagnostic_reuses_main']:
            reused+=1;assert tr['main_state_sha256']==tr['diagnostic_state_sha256'] and te['diagnostic_origin_predictions']==0
            np.testing.assert_array_equal(pd.read_csv(OUT/'scores'/f'{tag}.csv').to_numpy(),pd.read_csv(OUT/'diagnostics'/f'{tag}.csv').to_numpy())
        else:assert te['diagnostic_origin_predictions']==(len(expected) if job['diagnostic'] else 0)
        checks.append(dict(key=tag,all_origins=True,all_counts_match_original=True,validation_selection=True,pure_m1=True,frozen_stage1=True,initialization=True))
    for filename,count in [('primary_comparison.csv',2),('structural6.csv',6),('candidate_primary15.csv',15)]:
        df=pd.read_csv(OUT/filename);assert len(df)==count and (df.valid_replicates==10000).all()
        ordered=df.sort_values('p',kind='stable');corrected=np.minimum(1,np.maximum.accumulate(ordered.p.to_numpy()*(count-np.arange(count))))
        np.testing.assert_allclose(corrected,ordered.p_holm,rtol=1e-10,atol=1e-12)
    tables=[]
    for p in (OUT/'tables').glob('*.csv'):
        df=pd.read_csv(p);tex=p.with_suffix('.tex').read_text(encoding='utf-8');assert tex.count(chr(92)*2)==len(df)+1
        tables.append(dict(name=p.name,rows=len(df),tex_matches=True))
    assert len(tables)==9
    intact=integrity();assert intact['unchanged']
    runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'));runtime['final_total_wall_seconds']=time.time()-json.loads((HERE/'session.json').read_text(encoding='utf-8'))['start_unix'];write_json(OUT/'runtime.json',runtime)
    result=dict(all_passed=True,new_trains=25,new_test_sessions=25,diagnostics=17,diagnostics_reused=reused,old_models_retrained=0,
        formal_retries=0,protected_files=intact['files'],source_lock_unchanged=True,checks=checks,tables=tables)
    write_json(OUT/'audit/final_verification.json',result)
    report=HERE/'重叠子空间_25项比较报告.md';text=report.read_text(encoding='utf-8').split('\n\n## 最终独立核验')[0]
    text+=f'\n\n## 最终独立核验\n\n25组新增训练/测试、17条固定阶段诊断核验通过；{reused}条诊断复用主预测。0重跑、0个旧模型重训；全部评估起点、有效计数、评分哈希、初始化、纯M1来源、Stage1冻结和验证选点核验通过。2项、6项及15项Holm独立复算通过。{intact["files"]}个保护文件清单与SHA-256无变化。\n\n正式执行{runtime["execution_seconds"]/60:.2f}分钟；含准备、门禁、统计与本次核验总墙钟{runtime["final_total_wall_seconds"]/60:.2f}分钟。\n'
    report.write_text(text,encoding='utf-8');ra=json.loads((OUT/'report_audit.json').read_text(encoding='utf-8'));ra.update(final_verified=True,report_sha256=digest(report),verification_sha256=digest(OUT/'audit/final_verification.json'));write_json(OUT/'report_audit.json',ra)
    print('FINAL_AUDIT_PASSED',25,'wall_minutes',runtime['final_total_wall_seconds']/60,flush=True)

if __name__=='__main__':main()
