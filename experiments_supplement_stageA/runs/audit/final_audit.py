"""Post-run ledger verification and transparent statistical-resolution disclosure.
No training, model inference, checkpoint selection, or hypothesis changes.
"""
import sys,json,time,hashlib,shutil
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(HERE))
from registry import OUT,key,matrix,digest,write_json,source_manifest,integrity

tasks=matrix();checks=[];meta={}
assert len(tasks)==58
assert source_manifest()==json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
assert len(list((OUT/'registry').glob('*.train.json')))==58
assert len(list((OUT/'registry').glob('*.test.json')))==58
epochs=pd.read_json(OUT/'epochs.jsonl',lines=True)
for tag,job in tasks.items():
    tr=json.loads((OUT/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'))
    te=json.loads((OUT/'registry'/f'{tag}.test.json').read_text(encoding='utf-8'))
    assert tr['status']=='locked' and te['status']=='complete'
    assert tr['train_count']==te['train_count']==te['test_passes']==1
    assert digest(OUT/'cache'/f'{tag}.pt')==tr['checkpoint_sha256']==te['checkpoint_sha256']
    assert digest(OUT/'scores'/f'{tag}.csv')==te['score_sha256']
    assert digest(OUT/'scores'/f'{tag}.channels.csv')==te['channel_score_sha256']
    ds=(job['dataset'],job['scenario'])
    if ds not in meta:meta[ds]=json.loads((HERE/'data_cache'/f'{ds[0]}__{ds[1]}.json').read_text(encoding='utf-8'))
    md=meta[ds];score=pd.read_csv(OUT/'scores'/f'{tag}.csv')
    origins=np.arange(md['val_end'],md['shape'][0]-96+1,md['strides'][2])
    np.testing.assert_array_equal(score.origin,origins)
    assert te['origin_predictions']==len(origins)==te['metrics']['origins']
    for metric,num,den in [('mse','se','count'),('mae','ae','count'),('fault_mse','fault_se','fault_count'),('healthy_mse','healthy_se','healthy_count'),('reconstruction_mse','rec_se','rec_count')]:
        actual=score[num].sum()/score[den].sum() if score[den].sum()>0 else None
        if actual is None:assert te['metrics'][metric] is None
        else:assert np.isclose(actual,te['metrics'][metric],rtol=1e-12,atol=1e-12)
    if job['scenario']!='RealBlock':np.testing.assert_array_equal(score.fault_count+score.healthy_count,score['count'])
    else:assert (score.fault_count+score.healthy_count<=score['count']).all()
    ep=epochs[epochs.key==tag].sort_values('epoch');assert ep.epoch.is_unique
    chosen=ep.iloc[ep.val_mae.to_numpy().argmin()]
    assert tr['best_epoch']==int(chosen.epoch) and tr['selected_stage']==chosen.stage
    assert np.isclose(tr['best_validation_mae'],chosen.val_mae,atol=1e-12,rtol=1e-12)
    if tr['warmstart_s3_sha256']:
        s3=key(job['dataset'],job['scenario'],'S3_Base')
        assert tr['warmstart_s3_sha256']==digest(OUT/'cache'/f'{s3}.pt')
        assert ep[ep.stage=='Stage1'].epoch.tolist()==[1,2,3,4]
    checks.append(dict(key=tag,ledger=True,hashes=True,all_origins=True,metrics=True,validation_selection=True))

for d in ['Weather','AQBeijing66','AQBeijing_Heldout66']:
    a=json.loads((OUT/'registry'/f'{key(d,"O2","S4_Cluster_Full")}.train.json').read_text(encoding='utf-8'))
    b=json.loads((OUT/'registry'/f'{key(d,"O2","A3_LowRank_PlusConv")}.train.json').read_text(encoding='utf-8'))
    for k in ['total_relation_parameters','collaborator_parameters','temporal_parameters','total_model_parameters']:assert a[k]==b[k]
    hard=pd.read_csv(OUT/'memberships'/f'{key(d,"O2","A4_Cluster_Hard")}.csv',index_col=0)
    assert ((hard.iloc[:,:-1].to_numpy()!=0).sum(1)==1).all()

f=pd.read_csv(OUT/'paired_bootstrap_holm.csv')
families={}
for family,g in f.groupby('family'):
    g=g.dropna(subset=['p']).sort_values('p',kind='stable')
    expected=np.minimum(1,np.maximum.accumulate(g.p.to_numpy()*(len(g)-np.arange(len(g)))))
    np.testing.assert_allclose(expected,g.p_holm.to_numpy(),rtol=1e-12,atol=1e-12)
    families[family]=dict(hypotheses=len(g),minimum_raw_p=2/2001,minimum_possible_holm_p=min(1.,len(g)*2/2001),
                          rejection_possible_at_005=len(g)*2/2001<.05)
assert (f.valid_replicates==2000).all()
from report import weighted_station_margin,station_components
u=np.ones((66,11));comp=station_components(u)
assert np.isnan(weighted_station_margin(comp,np.array([6,0,0,0,0,0])))
np.fill_diagonal(comp,1e99)
assert weighted_station_margin(comp,np.array([3,3,0,0,0,0]))==0

intact=integrity();assert intact['unchanged']
metrics=pd.read_csv(OUT/'metrics.csv');relations=[]
for d in ['AQBeijing66','AQBeijing_Heldout66']:
    full=metrics[metrics.key==key(d,'O2','S4_Cluster_Full')].iloc[0]
    dense=metrics[metrics.key==key(d,'O2','A2_Dense_Exact')].iloc[0]
    relations.append(dict(dataset=d,full_relation=int(full.total_relation_parameters),dense_relation=int(dense.total_relation_parameters),
        saving_percent=100*(1-full.total_relation_parameters/dense.total_relation_parameters),mse_deterioration_percent=100*(full.mse/dense.mse-1)))
audit=dict(all_passed=True,unique_train=58,unique_test=58,formal_retries=0,skips=0,protected_files=intact['files'],
    source_lock_unchanged=True,all_checkpoint_score_hashes_verified=True,all_origins_verified=True,all_validation_selection_verified=True,
    capacities_matched=True,hard_single_assignment=True,bootstrap_replicates=2000,holm_recomputed=True,
    physical_self_pair_and_degenerate_guard=True,statistical_resolution=families,relations=relations,checks=checks)
write_json(OUT/'audit/final_verification.json',audit)

report=HERE/'阶段A_核心公平性与聚类归因裁定报告.md'
original=OUT/'audit/report_before_final_disclosure.md'
if not original.exists():shutil.copyfile(report,original)
text=original.read_text(encoding='utf-8')
note='''
> **终审必读：多重比较分辨率限制。** 本次预注册实现采用2000次重采样、双侧尾概率加一修正，最小可报告p值为2/2001≈0.0009995。A1和A2各包含100项检验，Holm首项门槛为0.0005，因而这两个家族在当前实现下数学上不可能通过0.05校正显著性，最小校正p约0.09995。这是本次统计设计的分辨率缺陷，不是模型效应为零的证据。J1、J2、J4已达到原文数值与未校正CI要求；表中的“正式未通过”保留冻结规则，但应解释为**校正确认受统计设计限制，不能据此否定公平性或物理结构效果**。不通过事后缩小家族、增加重采样或替换p值算法改写本轮确认性结论。将来验证需在读取新结果前另行预注册足够的p值分辨率及明确的主检验家族。

J3a未达原始增益条件，J6未满足完整模型最低MSE，二者不能归因于上述Holm分辨率限制。J3b仅按预注册点估计分支通过，故障平均收益的CI跨零，不应宣称显著优于硬聚类。J7所在A4家族有15项检验，可以通过校正，本次四项主要比较均通过。
'''
first,rest=text.split('\n',1);text=first+'\n\n'+note+'\n'+rest
text+='\n\n## 最终独立账本核验\n\n58个训练令牌、58个测试令牌全部完成；0次正式重试、0个跳过。检查点及评分文件哈希、全部评估起点、误差分子分母、最小验证MAE选点、S3热启动来源、低秩精确容量、硬聚类单簇归属均复核通过。2,919个保护文件无修改、新增或删除。J4强制单站抽样和重复站点自配对保护测试通过。详见 `runs/audit/final_verification.json`。\n'
text+='\n### 实测关系压缩与66通道点估计非劣\n\n| 数据集 | S4关系参数 | Dense关系参数 | 节省比例 | S4总体MSE退化 |\n|---|---:|---:|---:|---:|\n'
for r in relations:text+=f'| {r["dataset"]} | {r["full_relation"]} | {r["dense_relation"]} | {r["saving_percent"]:.4f}% | {r["mse_deterioration_percent"]:.4f}% |\n'
runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'));initial=json.loads((HERE/'session.json').read_text(encoding='utf-8'))['start_unix']
runtime['final_audit_total_wall_seconds']=time.time()-initial;write_json(OUT/'runtime.json',runtime)
text+=f'\n正式训练/评估/进程调度阶段 {runtime["execution_seconds"]/60:.2f} 分钟；含实现、门禁、冒烟、统计及终审的实际总墙钟 {runtime["final_audit_total_wall_seconds"]/60:.2f} 分钟。早期门禁曾修正标量逐字节比较工具错误，记录位于smoke/；该修正发生于正式开跑前，不涉及测试结果或训练重试。\n'
report.write_text(text,encoding='utf-8')
write_json(OUT/'report_audit.json',dict(completed=58,expected=58,inference_performed=False,report_sha256=digest(report),
    locked_report_source_unchanged=True,postrun_disclosure_source_sha256=digest(__file__),original_report_sha256=digest(original),final_verification_sha256=digest(OUT/'audit/final_verification.json')))
print(json.dumps({k:v for k,v in audit.items() if k!='checks'},ensure_ascii=False,indent=2))
print('WALL_MINUTES',runtime['final_audit_total_wall_seconds']/60)
