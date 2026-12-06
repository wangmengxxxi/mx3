"""Post-run interpretation only: no model loading, training, or inference."""
from pathlib import Path
import json, hashlib, shutil
import pandas as pd

HERE = Path(__file__).resolve().parents[2]
OUT = HERE / 'runs'
report = HERE / '方案一_全链路定稿确认报告.md'
original = OUT / 'audit/自动生成报告原稿.md'
if not original.exists():
    shutil.copyfile(report, original)

text = """# 中期前验证：五个问题的结论与写作建议

**建议按现有主线继续准备中期和撰写论文，无需因局部结果推翻方案。** 106项任务、34个固定第4轮诊断全部完成，0重跑、0跳过；正式批量执行98.95分钟。七个历史目录共3,367个文件的清单与SHA-256核验通过。全部两阶段模型仅使用本轮纯M1热启动，无教师或对齐损失；六项ChannelTokenFormer均跑通。

五个疑问现在都有对应实测答案，但结论有强弱和适用范围。K1、K2、K3、K4、K6通过；K5、K7未完全达到预注册目标。不能把“完成验证”写成“所有风险已排除”。

## 五个问题的直接判断

| 问题 | 本轮结论 | 数值依据与中期表述 |
| --- | --- | --- |
| 1. 裁剪＋慢基线成立吗，会不会拖累C1？ | 本轮支持该组合，没有出现C1平均退化。 | C1三数据集×三种子中，M1对M0总体MSE平均下降5.37%，M2对M0下降8.61%；M2对M1下降3.45%，95%CI为[2.35%,4.53%]，9/9单元获益。O2三种子汇总，M2对M1故障MSE下降23.10%，95%CI为[16.82%,27.96%]。可以保留第3章组合，但不将有限场景结果扩大为所有缺失机制均有效。 |
| 2. 慢基线能否超过公平单通道卷积？ | 在本轮指定配置下可以，支持简约性。 | O1+O2六单元中，M2对修复B2总体MSE下降4.10%，95%CI为[2.89%,5.20%]；故障MSE下降3.60%，未校正95%CI为[0.09%,6.75%]，两项均6/6单元获益。RealBlock两项分别下降3.65%、13.72%。前端参数分别为N与545N；66通道为66与35,970。两者共享DUET主干，但M2额外使用192有效点历史，不称严格等容量，也不称信息预算完全相同。 |
| 3. 健康通道退化及阶段混杂解决了吗？ | 汇总层面未复现旧账本的系统性退化，局部退化仍存在；阶段因素确实值得说明。 | 全部17配对单元，M4对M2健康MSE平均下降0.02%，95%CI为[-0.39%,0.45%]，应写“总体接近”，不是统计等效或零负迁移证明。固定第4轮平均下降0.82%，95%CI为[0.53%,1.17%]。前六站O2主选点健康误差仍恶化5.91%，固定第4轮仅改善0.03%；Weather/O2三种子健康误差平均恶化0.13%。必须保留这些局部代价，不用固定阶段结果替换主表。 |
| 4. 新模型结果跨种子稳定吗？ | 核心故障恢复方向稳定，健康指标及外部对手比较仍有波动。 | O2三数据集×三种子中，M2对M1、M4对M2的总体与故障MSE都9/9单元改善。M4对M2故障收益平均10.04%，95%CI为[7.18%,12.98%]；逐数据集均3/3种子获益。M4对Ridge总体与故障各8/9单元获益。三种子Mean±样本Std已交付；时间块CI不代表对所有训练种子的总体推断。 |
| 5. Weather和Ridge是否仍接近？ | O2故障预测优势仍有限，属于可接受且应披露的边界。 | Weather/O2三个种子总体降幅分别为-0.09%、3.54%、5.84%，各自95%CI均跨零；故障降幅为-5.25%、0.56%、6.52%，等权平均仅0.61%。O1单种子总体下降7.44%，95%CI为[2.99%,12.11%]。因此不能写Weather全场景无优势，也不能写全面超过Ridge；瞬时相关结构仅为可能解释。 |

相对降幅为1−目标误差/基线误差，正值表示改善。除明确说明主族Holm的项目外，本摘要CI为未校正配对块区间。模型、数据场景与种子等权聚合按预先锁定范围执行；不能用不同汇总范围互相替代。

## 第4章与两个未通过项

M4相对M2的故障MSE净收益在O1为9.54%、O2三种子为10.04%、RealBlock为14.37%，三项均通过15项主族Holm校正。该结果支持“单通道抗损基础上的跨通道协同恢复”，无需以所有结构条件通过为前提。

**K5未通过，主要是前六站开发数据的稠密图精度差距。** 66通道关系参数从4,422降至2,530，节省42.79%；但前六站O2的Full总体MSE比Dense高6.14%，超过1%的预设上限。后六站O2高0.62%，RealBlock低0.05%，两者处于预设范围。Weather/O2高2.09%，且21通道并无关系参数压缩优势。四结构单元软聚类活跃簇数为7/11/11/11，硬聚类为5/9/8/11；软聚类故障MSE平均下降2.38%，但RealBlock活跃簇数相同，不能声称所有场景都消除死簇。O2两个北京数据集的同要素耦合margin虽为正，但低于硬聚类；RealBlock则更高，不能声称物理成簇指标全面优于硬划分。

关系压缩只指关系参数。66通道Full协同模块总参数77,112，大于Dense的53,132；整个模型分别为4,758,413与4,734,433。因此应写“压缩关系参数并形成可审计簇结构”，不写“总模型更小”或“普遍保持稠密图同等精度”。

**K7未通过，原因是对Ridge的历史重构优势尚未达到显著性。** RealBlock故障预测MSE按M1→M2→M4为1.29535→0.95305→0.81609，历史重构MSE为1.40749→0.88419→0.40961，递进顺序成立。M4对Ridge故障预测下降10.33%，95%CI为[3.53%,22.70%]，Holm p=0.0030；重构点估计下降32.73%，但95%CI为[-1.48%,61.79%]、Holm p=0.0652。因此真实读数遮挡下的预测有效性得到支持，不能将重构对强基线的显著优势写成已经证实。

## 可直接采用的中期口径

- 第3章保留“双判据因果裁剪＋慢统计阻尼”的组合，强调本轮纯M1热启动下的递进效果，以及少参数前端的效果与复杂度权衡。
- 第4章以“留一跨通道协同恢复带来故障预测净收益”为主要性能主张；软重叠聚类强调66通道关系压缩、簇使用与可检查的跨站要素结构，保留相对稠密图的精度权衡。
- 将“健康通道零负迁移”改为“汇总健康误差接近，部分单元存在代价；固定阶段诊断显示阶段选择与联合训练可能参与差异”。该诊断减少混杂，不能单独确认因果机制。
- Weather/O2与Ridge接近作为边界呈现；RealBlock预测和重构的证据强度分开陈述。

本次结果足以支撑中期汇报与后续章节推进。后续若坚持“所有66通道精度非劣”或“真实重构显著超过Ridge”的更强主张，再在预先冻结的新方案上针对前六站差距、健康局部退化及独立真实遮挡块开展补实验；本次不根据测试结果调参重跑。现有证据并不要求立即重构整个架构，也没有证明后续所有问题都已排除。

后六站曾在阶段A使用，本轮为冻结方案后的重复验证，不能称从未接触的外部测试集。单通道仅指新增前端，DUET主干仍有原本的通道建模。主报告保留全部数值、15项主检验、探索明细、参数与耗时、RAIN初末门控及固定阶段对照。
"""

summary = HERE / '中期五问结论摘要.md'
summary.write_text(text, encoding='utf-8')
body = report.read_text(encoding='utf-8')
marker = '\n\n## 终审解读：中期推进与五问结论\n\n'
body = body.split(marker)[0]
body += marker + '\n'.join(text.splitlines()[2:])
report.write_text(body, encoding='utf-8')

answers_path = OUT / '五个问题答复.csv'
answers = pd.read_csv(answers_path)
decisions = [
    '本轮支持第3章组合；M2对M1在C1九单元全部改善。可继续写作，不宣称任意缺失机制均有效。',
    '本轮指定配置下慢基线总体与故障六单元均优于B2，支持少参数前端的简约性；不称严格等容量或普遍优于神经网络。',
    '汇总健康误差接近，但前六站O2主选点仍恶化5.91%；固定阶段差异明显缩小。保留局部代价与阶段诊断，不主张零负迁移。',
    '核心故障收益跨种子方向稳定：O2中M2对M1及M4对M2总体/故障均9/9改善；健康指标仍有波动。',
    'Weather/O2对Ridge总体2/3种子胜出、故障平均仅改善0.61%，逐种子CI跨零；O1总体改善7.44%。将O2优势有限作为适用边界。'
]
answers['中期与论文影响'] = decisions
answers.to_csv(answers_path, index=False)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

evidence = dict(training_source_changed=False, inference_performed=False,
                original_report_sha256=digest(original),
                summary_sha256=digest(summary), report_sha256=digest(report),
                answers_sha256=digest(answers_path),
                reason='仅补充对已锁定结果的中文解释，不修改任何指标、判据或模型结果。')
(OUT / 'audit/narrative_addendum.json').write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding='utf-8')
ra_path = OUT / 'report_audit.json'
ra = json.loads(ra_path.read_text(encoding='utf-8'))
ra.update(report_sha256=digest(report), summary_sha256=digest(summary), narrative_addendum=True)
ra_path.write_text(json.dumps(ra, ensure_ascii=False, indent=2), encoding='utf-8')
print('NARRATIVE_FINALIZED')
