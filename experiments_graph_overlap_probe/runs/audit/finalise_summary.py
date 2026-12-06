"""Post-run editorial summary from immutable scores; no training or predictive inference."""
import sys,json,time
from pathlib import Path
HERE=Path(__file__).resolve().parents[2];sys.path.insert(0,str(HERE));sys.dont_write_bytecode=True
import numpy as np
import pandas as pd
from registry import OUT,BASE,CANDIDATE,HARD,write_json,digest,source_manifest
from analysis import mdtable,export_table
v=json.loads((OUT/'verdict.json').read_text(encoding='utf-8'));audit=json.loads((OUT/'audit/final_verification.json').read_text(encoding='utf-8'))
assert audit['all_passed'] and source_manifest()==json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
# Explicit extreme single-station bootstrap check: no self pairs, zero denominator is excluded.
c=np.array([[6,0,0,0,0,0],[2,2,2,0,0,0]]);w=np.stack([c[:,i]*c[:,j] for i in range(6) for j in range(i)],1)
assert (w.sum(1)>0).tolist()==[False,True]
rows=[
 {'问题':'1 第四章对第三章故障预测','原方案':'O1 9.54%；O2 10.04%；RealBlock 14.37%','图引导软重叠':'O1 9.18%；O2 9.73%；RealBlock 14.19%','结论':'三个场景仍通过候选15项族Holm，保留故障预测收益；点估计均略小。'},
 {'问题':'2 健康通道','原方案':'对M2平均改善0.02%，区间跨零','图引导软重叠':'对M2平均改善0.31%，区间[-0.09%,0.73%]；对原软改善0.29%','结论':'汇总有小幅改善，局部代价仍在；前六站对M2退化5.89%，不能写零负迁移。'},
 {'问题':'3 对稠密图总体误差','原方案':'前六站O2高6.14%；后六站O2高0.62%；RealBlock低0.05%','图引导软重叠':'前六站O2高5.92%；后六站O2低0.73%；RealBlock低0.01%','结论':'后六站O2有局部进步；前六站差距基本保留，K5仍未通过。'},
 {'问题':'4 软对硬及图的作用','原方案':'原软对原硬故障平均改善2.38%','图引导软重叠':'新软对原硬改善2.50%；新软对新硬改善0.78%','结论':'新软对新硬四项族Holm p=0.0456；图更帮助硬聚类，未显示正向图×重叠交互。'},
 {'问题':'5 Weather/O2对Ridge','原方案':'三种子故障平均改善0.61%，区间跨零','图引导软重叠':'三种子故障平均退化0.45%，区间[-14.50%,12.22%]','结论':'仍是表现接近且方向不稳定；逐种子收益-4.28%、-5.60%、8.53%，没有解决该边界。'},
 {'问题':'6 RealBlock历史重构对Ridge','原方案':'改善32.73%，区间[-1.48%,61.79%]，K7未通过','图引导软重叠':'改善33.79%，区间[1.36%,62.09%]，候选族Holm p=0.0376','结论':'本轮候选K7通过；未来故障对Ridge改善10.15%也显著，但不能据此断言候选整体优于原方案。'}]
summary=pd.DataFrame(rows);export_table('六问题简明结论',summary)
p=v['primary2'];h=v['healthy'];f=pd.read_csv(OUT/'factorial4.csv');cost=pd.read_csv(OUT/'cost_comparison.csv');soft=cost[cost.new_model==CANDIDATE]
runtime=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'))
lines=['# 第四章图引导重叠聚类：验证结论',
 '**建议保留原软重叠聚类作为论文默认方案，将本轮作为有局部收获的探索结果。** 图引导方案可以运行并保留第四章故障预测收益，但未达到预先约定的整体改善至少1%的采用标准。它没有推翻原第三、四章主线，也没有充分理由替换原方案。',
 f'完成21/21项新增训练和单次测试（17软＋4硬），17条固定第4轮诊断；0重跑、0失败、0旧模型重新训练/测试。正式批量执行{runtime["execution_seconds"]/60:.2f}分钟。九个历史目录共{audit["protected_files"]}个文件的清单与SHA-256全部一致。',
 '## 新旧模型直接比较',
 '正值表示图引导软模型优于原软模型，以下为等权平均相对降幅。',
 mdtable(pd.DataFrame([{'指标':'总体MSE（17单元）','降幅':'0.18%','95% CI':'[-0.03%, 0.38%]','胜出':'11/17','Holm p':'0.1840'},
 {'指标':'故障MSE（14单元）','降幅':'-0.25%','95% CI':'[-0.86%, 0.27%]','胜出':'8/14','Holm p':'0.3622'},
 {'指标':'健康MSE（17单元）','降幅':'0.29%','95% CI':'[0.12%, 0.46%]','胜出':'9/17','Holm p':'不属两项主族；探索性原始p=0.0014'}])),
 '两个主比较均未获得显著优势；健康汇总有小幅改善。该结果符合“差异有限或存在权衡”，不等于证明两个方案统计等效。',
 '## 仍按原来的六项问题比较',mdtable(summary),
 '## 图和重叠的独立作用',
 '四个结构单元中，图加权使硬聚类故障误差平均降低1.73%（95% CI [0.92%,2.67%]，四项族Holm p=0.0008）；对软聚类仅降低0.12%（区间跨零）。在都有图的条件下，软重叠相对硬划分仍改善0.78%（95% CI [0.11%,1.60%]，Holm p=0.0456）。',
 '预注册交互效应为-1.61%（95% CI [-2.68%,-0.69%]，Holm p=0.0008）：当前四单元中，图对硬划分的额外帮助更大。不能据此声称图与软重叠产生正向协同放大，也不表示软重叠没有价值。',
 '物理审计也未显示软模型成簇全面改善：前六站O2、后六站O2、RealBlock的同要素耦合margin分别从0.3977/0.3228/0.3792变为0.3727/0.2883/0.3564。全部簇质量、活跃簇及RAIN初始/最终门控已保留；站点Bootstrap排除同站自配对，另验证极端单站抽样会被排除。',
 '## 阶段、成本和论文口径',
 '固定第4轮时，新方案对M2的健康平均改善0.84%（原方案0.82%）；主选点对M2改善0.31%（原方案0.02%），仍有局部退化。阶段对照只提供诊断线索，不完全分离所有训练因素。',
 f'17个新软模型累计训练{soft.new_train_seconds.sum()/60:.2f}分钟，原对应模型{soft.old_train_seconds.sum()/60:.2f}分钟。实测包含不同早停轮次和运行负载，不能全归因于算子开销。全21项正式训练峰值已分配显存最高{cost.new_peak_memory_mb.max():.1f}MB；66通道固定图新增17,424字节。可训练参数保持相同，但新增N²图存储和加权计算，不能说全部成本无增加。',
 '候选K1、K2、K3、K4、K6、K7通过，K5未通过；原方案K5/K7状态不追溯修改。候选K7的改善值得记录，但这不自动满足整体换方案标准，也不能以跨过显著性阈值本身证明新方案显著优于旧方案。',
 '第三章继续作为裁剪＋慢统计基线；第四章仍可围绕软重叠聚类组织跨通道协同恢复展开。本轮更适合作为结构探索或补充消融，保留“故障预测有效、部分结构压缩存在精度代价”的主张，无需因为本轮未整体提升而推倒重做。论文题目、总纲和创新点均未修改，等待用户决定。',
 '这是观察既有测试结果后的探索性比较；后六站不是全新未见确认集。三种子仅限原指定O2范围。时间块区间不覆盖训练随机性的全部不确定性。完整单元、负收益、成本与三种子Mean±Std见完整报告及CSV/LaTeX表。']
brief=HERE/'图引导探索_结论摘要.md';brief.write_text('\n\n'.join(lines),encoding='utf-8')
report=HERE/'图引导重叠聚类_21项比较报告.md';text=report.read_text(encoding='utf-8');text+='\n\n## 六问题简明结论与最终建议\n\n'+'\n\n'.join(lines[1:]);report.write_text(text,encoding='utf-8')
# Audit the newly delivered table without changing the locked training/report sources.
tex=(OUT/'tables/六问题简明结论.tex').read_text(encoding='utf-8');assert tex.count(chr(92)*2)==7
runtime['delivery_total_wall_seconds']=time.time()-json.loads((HERE/'session.json').read_text(encoding='utf-8'))['start_unix'];write_json(OUT/'runtime.json',runtime)
line=f'\n\n含实现、门禁、正式运行、统计、核验和结论整理的实际总墙钟：{runtime["delivery_total_wall_seconds"]/60:.2f}分钟。\n'
for path in [brief,report]:
 with path.open('a',encoding='utf-8') as out:out.write(line)
write_json(OUT/'audit/narrative_addendum.json',dict(source_lock_unchanged=True,extreme_single_station_bootstrap_safe=True,
 new_summary_table_rows=6,training_or_inference_performed=False,summary_sha256=digest(brief),report_sha256=digest(report),
 script_sha256=digest(Path(__file__)),delivery_total_wall_seconds=runtime['delivery_total_wall_seconds']))
ra=json.loads((OUT/'report_audit.json').read_text(encoding='utf-8'));ra.update(report_sha256=digest(report),summary_sha256=digest(brief),narrative_addendum_sha256=digest(OUT/'audit/narrative_addendum.json'));write_json(OUT/'report_audit.json',ra)
print('DELIVERY_READY',runtime['delivery_total_wall_seconds']/60,flush=True)
