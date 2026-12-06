"""Post-run narrative and delivery audit; no predictive inference or training."""
import sys,json,time
from pathlib import Path
HERE=Path(__file__).resolve().parents[2];sys.path.insert(0,str(HERE));sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from registry import OUT,BASE,CANDIDATE,HARD,CAPACITY,source_manifest,digest,write_json
from analysis import mdtable,export_table
v=json.loads((OUT/'verdict.json').read_text(encoding='utf-8'));audit=json.loads((OUT/'audit/final_verification.json').read_text(encoding='utf-8'));assert audit['all_passed']
assert source_manifest()==json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
# Deterministic extreme-site-bootstrap exclusion test, without changing sampled results.
c=np.array([[6,0,0,0,0,0],[2,2,2,0,0,0]]);w=np.stack([c[:,i]*c[:,j] for i in range(6) for j in range(i)],1);assert (w.sum(1)>0).tolist()==[False,True]
rows=[
 {'问题':'1 第四章对第三章故障预测','原方案':'O1 9.54%；O2 10.04%；RealBlock 14.37%','子空间方案':'O1 8.74%；O2 10.92%；RealBlock 14.26%','结论':'三场景均通过候选15项族Holm；O2点估计提高，另两场景略降。'},
 {'问题':'2 健康通道','原方案':'对M2平均改善0.02%，区间跨零','子空间方案':'对M2平均退化0.07%，区间[-0.50%,0.39%]；前六站退化6.02%','结论':'汇总接近，仍有局部代价；Weather/O2对M2平均退化1.16%，未解决零负迁移问题。'},
 {'问题':'3 对稠密图总体误差','原方案':'前六站O2高6.14%；后六站O2高0.62%；RealBlock低0.05%','子空间方案':'前六站O2高6.10%；后六站O2高0.62%；RealBlock低0.07%','结论':'差距基本不变。66通道关系参数节省降至26.37%，原K5未通过。'},
 {'问题':'4 软对硬及容量归因','原方案':'原软对原硬故障改善2.38%','子空间方案':'新软对原硬改善2.93%；新软对新硬改善2.44%；对容量池化故障退化0.07%','结论':'重叠对硬划分仍有效；未证明子空间优于同参数池化，不能独立归因于子空间。'},
 {'问题':'5 Weather/O2对Ridge','原方案':'故障三种子平均改善0.61%，区间跨零','子空间方案':'平均改善2.76%，95% CI [-10.01%,14.73%]','结论':'点估计提高，逐种子-3.30%、2.90%、8.67%，区间仍跨零，尚非稳定明确优势。'},
 {'问题':'6 RealBlock对Ridge','原方案':'历史重构改善32.73%，区间[-1.48%,61.79%]','子空间方案':'历史重构改善32.53%，区间[-3.19%,61.71%]；未来故障改善10.22%','结论':'未来故障预测仍显著，历史重构证据仍不足；候选K7未通过。'}]
summary=pd.DataFrame(rows);export_table('六问题简明结论',summary)
metrics=pd.read_csv(OUT/'metrics.csv');cost=pd.read_csv(OUT/'cost_comparison.csv');soft=cost[cost.new_model==CANDIDATE]
loading=pd.read_csv(OUT/'loading_summary.csv');ls=loading[loading.model==CANDIDATE]
physical=pd.read_csv(OUT/'structure.csv');phys=physical[(physical.model.isin(['M4_Cluster_Full',CANDIDATE]))&(physical.seed==2021)&physical.dataset.str.startswith('AQBeijing')&physical.scenario.isin(['O2','RealBlock'])]
print('PHYSICAL',phys[['dataset','scenario','model','coupling_margin']].to_string(index=False))
runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'))
lines=['# 第四章重叠子空间：最终探索结论',
 '**建议继续采用原软重叠聚类作为论文默认方案，结束本轮预定结构探索。** 新方案保留了第四章对第三章的故障预测收益，并有局部改善，但没有达到事先规定的至少1%总体或故障平均改善标准，也未显示超出同容量池化的明确优势。没有必要因此推倒原第三、四章主线。',
 f'完成25/25项新增训练及单次测试：17个子空间软模型、4个硬模型、4个同容量池化；17条固定第4轮诊断。正式0失败、0重试、0个旧模型重训或重测。批量训练及评分执行{runtime["execution_seconds"]/60:.2f}分钟，{audit["protected_files"]}个历史文件清单及SHA-256均未变化。',
 '## 与原软聚类直接比较',
 mdtable(pd.DataFrame([{'指标':'总体MSE：17单元','平均相对降幅':'0.11%','95% CI':'[-0.11%,0.32%]','胜出':'11/17','Holm p':'0.6147'},
 {'指标':'故障MSE：14单元','平均相对降幅':'0.45%','95% CI':'[-0.49%,1.25%]','胜出':'10/14','Holm p':'0.6147'},
 {'指标':'健康MSE：17单元','平均相对降幅':'-0.08%','95% CI':'[-0.25%,0.09%]','胜出':'6/17','Holm p':'探索性原始p=0.3518，不在两项主族'}])),
 '正降幅表示子空间方案更好，负值表示退化。两个主要比较区间跨零，未获得明确整体提升；这不等于统计等效证明。按锁定规则属于“差异有限或存在权衡”。',
 '## 仍按六个问题作答',mdtable(summary),
 '## 子空间机制与增加容量的区别',
 '四个结构单元中，新软模型对原软模型故障误差平均降低0.56%（95% CI [0.16%,0.97%]，六项族Holm p=0.0410），存在小幅局部收益；新软对子空间硬模型降低2.44%（95% CI [1.75%,3.30%]，Holm p=0.0012）。',
 '但子空间软模型对同容量池化总体平均退化0.02%（95% CI [-0.13%,0.10%]），故障平均退化0.07%（95% CI [-0.37%,0.22%]），两者Holm p均为1。不能据四单元相对原模型的小幅收益声称已证明子空间拟合优于普通容量扩展。也不能据不显著反过来证明增加参数就是唯一原因。',
 '子空间对硬划分故障收益0.50%，区间跨零；重叠与子空间的交互效应0.05%，区间[-1.03%,1.06%]，未显示明确正交互。三个家族（新旧2项、结构6项、原K15项）分别校正，没有混为一族或按结果更换检验。',
 '## 参数、计算及子空间实际使用',
 f'66通道关系参数2530→3256，协同参数77112→77838，总模型参数4758413→4759139。相对Dense的关系参数节省为26.37%，不再满足原K5的35%门槛；两种新增软前端参数和卷积容量完全相同。',
 f'17个完整候选累计训练{soft.new_train_seconds.sum()/60:.2f}分钟，原对应任务{soft.old_train_seconds.sum()/60:.2f}分钟；受早停轮数及运行负载影响，不能全部归因为算子开销。全25项正式训练峰值已分配显存最高{cost.new_peak_memory_mb.max():.1f}MB。各任务训练及推理耗时见metrics.csv、cost_comparison.csv。',
 f'新增坐标确实更新：17个软模型的簇坐标更新RMS均值{ls.coordinate_update_rms.mean():.4f}。保存了全部初始/最终坐标和隶属度；按预先的1e-4方差审计阈值，{int(ls.near_collapsed.fillna(False).sum())}个有质量簇被标记为近塌缩，空簇单独记不可评估。参数更新本身不能证明物理因素已被正确识别。',
 mdtable(phys[['dataset','scenario','model','active_clusters','coupling_margin']]),
 '全部簇质量与RAIN初始/最终门控保留；同要素耦合margin使用全站点审计，站点Bootstrap排除重复抽样产生的同站自配对，极端单站抽样除零保护另行核验通过。',
 '## 阶段诊断、K判据与论文建议',
 '固定第4轮时，新方案对M2的健康平均改善0.88%，原方案0.82%；主选点时新方案对M2平均退化0.07%。Weather/O2新方案对M2主选点平均退化1.16%，固定第4轮平均改善2.05%。阶段对照提供线索，不完全分离联合训练的全部因素，不作为重新选点的依据。',
 '候选K1、K2、K3、K4、K6通过，K5和K7未通过。K5参数条件失败是新增容量的预期代价，同时前六站精度差距仍在；K7历史重构对Ridge的区间仍跨零。两者均完整披露，不作为否定整篇硕士论文的理由。',
 '第三章继续围绕裁剪与慢统计基线；第四章继续围绕软重叠聚类组织跨通道协同恢复。原方案已有故障预测收益和重叠对硬划分的证据。本轮可作为补充消融或未采用结构探索，不建议为了很小且未明确归因的收益增加正文主模型复杂度。',
 '本轮是观察既有结果后的探索性比较，后六站不是全新未见确认集。三种子仅限原指定O2范围，时间块区间不覆盖训练随机性的全部不确定性。本轮结束后不再自动追加算法或调参搜索；论文题目、总纲、创新点和原报告未修改，等待用户决定。']
brief=HERE/'子空间探索_结论摘要.md';brief.write_text('\n\n'.join(lines),encoding='utf-8')
report=HERE/'重叠子空间_25项比较报告.md';body=report.read_text(encoding='utf-8');body+='\n\n## 六问题简明结论与最终建议\n\n'+'\n\n'.join(lines[1:]);report.write_text(body,encoding='utf-8')
tex=(OUT/'tables/六问题简明结论.tex').read_text(encoding='utf-8');assert tex.count(chr(92)*2)==7
runtime['delivery_total_wall_seconds']=time.time()-json.loads((HERE/'session.json').read_text(encoding='utf-8'))['start_unix'];write_json(OUT/'runtime.json',runtime)
line=f'\n\n含实现、门禁、正式运行、统计、独立核验及交付整理的实际总墙钟：{runtime["delivery_total_wall_seconds"]/60:.2f}分钟。\n'
for p in [brief,report]:
 with p.open('a',encoding='utf-8') as f:f.write(line)
write_json(OUT/'audit/narrative_addendum.json',dict(source_lock_unchanged=True,extreme_single_station_bootstrap_safe=True,
 summary_table_rows=6,training_or_predictive_inference_performed=False,summary_sha256=digest(brief),report_sha256=digest(report),
 script_sha256=digest(Path(__file__)),delivery_total_wall_seconds=runtime['delivery_total_wall_seconds']))
ra=json.loads((OUT/'report_audit.json').read_text(encoding='utf-8'));ra.update(report_sha256=digest(report),summary_sha256=digest(brief),narrative_addendum_sha256=digest(OUT/'audit/narrative_addendum.json'));write_json(OUT/'report_audit.json',ra)
print('DELIVERY_READY',runtime['delivery_total_wall_seconds']/60,flush=True)
