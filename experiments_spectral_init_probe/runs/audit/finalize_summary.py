"""Editorial interpretation of locked results; no model inference."""
from pathlib import Path
import json,time,hashlib,sys
import pandas as pd
HERE=Path(__file__).resolve().parents[2];sys.path.insert(0,str(HERE))
from registry import OUT,BASE,digest,source_manifest,integrity,write_json
from analysis import mdtable

assert source_manifest()==json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
v=json.loads((OUT/'verdict.json').read_text(encoding='utf-8'));assert v['recommendation']=='差异有限或存在权衡'
g=pd.read_csv(OUT/'paired_gains.csv');g=g[(g.variant=='main')&(g.scenario=='O2')&g.dataset.isin(['AQShunyi','Weather','AQBeijing_Heldout66'])]
rows=[]
for (d,metric),df in g.groupby(['dataset','metric']):
    assert len(df)==3
    row=dict(dataset=d,metric=metric,wins=int((df.gain>0).sum()),n=3,mean_gain=float(df.gain.mean()),sample_std_gain=float(df.gain.std(ddof=1)))
    row.update({f'seed{int(r.seed)}':r.gain for r in df.itertuples()});rows.append(row)
consistency=pd.DataFrame(rows);consistency.to_csv(OUT/'seed_gain_consistency.csv',index=False)
stage=pd.read_csv(OUT/'tables/表3_固定阶段诊断.csv');worst=[]
for label in ['old','new']:
    col='main_'+label+'_healthy_vs_M2';r=stage.loc[stage[col].idxmin()]
    worst.append(dict(model=label,dataset=r.dataset,scenario=r.scenario,seed=int(r.seed),gain=float(r[col]),degradation=-float(r[col])))
pd.DataFrame(worst).to_csv(OUT/'worst_healthy_units.csv',index=False)
runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'))
summary=f'''# 谱聚类初始化探索：结果与建议

**建议保持原软重叠聚类方案。** 本次谱分组中心初始化不是失败方案：它保留了原有故障预测收益，并有部分小幅改善。但总体收益有限，尚未解决此前最重要的局部不足，按预先锁定规则属于“差异有限或存在权衡”，不足以建议更换主方法。

完成17/17项新增训练与测试、17条固定第4轮诊断；原106项实验只读复用，无重训、无重新测试。正式执行{runtime['execution_seconds']/60:.2f}分钟。4,295个历史文件清单和SHA-256核验通过，模型和论文定稿文档未切换。

## 新初始化本身带来多少收益

| 对原软聚类的比较 | 平均改善 | 未校正95%CI | 胜出单元 |
| --- | --- | --- | --- |
| 总体MSE，17单元 | 0.16% | [-0.03%, 0.37%] | 10/17 |
| 故障MSE，14单元 | 0.57% | [-0.06%, 1.27%] | 10/14 |
| 健康MSE，17单元 | 0.02% | [-0.11%, 0.15%] | 7/17 |

总体与故障两项主比较的Holm p均为0.1612，未达到显著性；改善点估计也均未达到预设的1%实用采用门槛。这不证明两者统计等效，只说明本次没有充分证据认定谱初始化带来明确整体优势。

## 六项问题是否改善

| 问题 | 原方案 | 谱初始化 | 判断 |
| --- | --- | --- | --- |
| 对第三章M2的故障预测收益 | O1/O2/RealBlock：9.54% / 10.04% / 14.37% | 9.22% / 10.91% / 14.16% | 核心故障收益保留，O2略升、另两类略降；K3仍通过。 |
| 健康通道对M2 | 全17单元平均改善0.02%；最差前六站O2退化5.91% | 平均改善0.04%；同一最差单元退化5.82% | 汇总仍接近，局部代价基本未解决。Weather/O2平均退化由0.13%变为0.34%。 |
| 66通道对稠密图总体误差 | 前六站O2高6.14%；后六站O2高0.62%；RealBlock低0.05% | 分别高5.91%、高0.63%、低0.07% | 前六站差距仅缩小约0.23个百分点，K5仍未通过。 |
| 对硬聚类的故障收益 | 四结构单元平均改善2.38% | 平均改善2.89% | 有小幅增益，但Weather/O2活跃簇从7降为6；其他三个结构单元仍为11，不存在全面结构提升。 |
| Weather/O2对Ridge | 三种子故障平均改善0.61% | 改善1.75%，95%CI [-11.01%,13.98%] | 点估计改善，但仍无稳定明确优势。 |
| RealBlock重构对Ridge | 改善32.73%，95%CI [-1.48%,61.79%] | 改善32.04%，95%CI [-4.21%,61.73%] | 没有改善该证据边界，K7仍未通过；故障预测对Ridge仍改善10.11%并通过候选15项族校正。 |

固定第4轮健康指标相对M2，原方案平均改善0.82%、谱初始化0.87%，差异很小；两者均不能替代主选点结果。阶段诊断用于说明差异，不据其选择更有利的测试结果。

候选方案K1、K2、K3、K4、K6通过，K5、K7未达到预设目标，整体状态与原方案相同。K1/K2直接复用未变化的M1/M2结果，其余按原15项假设定义重新计算；这套探索性判据与新旧初始化的2项主比较分开校正。

## 三种子收益方向

下表比较谱初始化与原软聚类，正值有利；单位为相对降幅的小数。仅AQShunyi、Weather、后六站O2各有3个候选种子。

{mdtable(consistency)}

## 如何使用本次结果

继续以原方案准备论文即可，本次作为“谱聚类初始化的补充探索”保留。它说明：在当前相关性嵌入、结构正则和恢复网络下，仅更换原型初值未形成足够大的整体收益。不能由此推断所有图聚类方法都无效，也不能断言前六站差距的原因已经查明。

本轮不再依据这些测试结果继续筛选簇数、构图规则或初始化版本，不自动加入谱聚类到论文主方法。若用户决定保留为补充消融，可使用独立比较报告与表格；题目、总纲、创新点和原确认报告均保持原样。

两版本仅P初值不同，E、其他参数初值、门控、参数量、损失、原型训练机制和预算相同；全部单元初始软归属的主簇与谱分组一致，但训练后仍可能出现低质量簇。本次没有增加新的图损失或图神经网络。

此实验基于已观察原结果提出，属于探索，不是新的未见集确认。时间块区间不替代训练种子总体不确定性。统计学显著与毕业论文是否可继续推进也不是同一个判断。
'''
dest=HERE/'谱初始化探索_结论摘要.md';dest.write_text(summary,encoding='utf-8')
report=HERE/'谱聚类初始化_17单元比较报告.md';text=report.read_text(encoding='utf-8');marker='\n\n## 终审解释与建议\n\n'
text=text.split(marker)[0]+marker+'\n'.join(summary.splitlines()[2:]);report.write_text(text,encoding='utf-8')
intact=integrity();assert intact['unchanged']
runtime['delivery_wall_seconds']=time.time()-json.loads((HERE/'session.json').read_text(encoding='utf-8'))['start_unix'];write_json(OUT/'runtime.json',runtime)
write_json(OUT/'audit/narrative_addendum.json',dict(inference_performed=False,training_source_changed=False,report_sha256=digest(report),summary_sha256=digest(dest),protected_unchanged=True,delivery_wall_minutes=runtime['delivery_wall_seconds']/60))
ra=json.loads((OUT/'report_audit.json').read_text(encoding='utf-8'));ra.update(report_sha256=digest(report),summary_sha256=digest(dest),narrative_addendum=True);write_json(OUT/'report_audit.json',ra)
print('DELIVERY_READY',runtime['execution_seconds']/60,runtime['delivery_wall_seconds']/60)
