"""Re-export saved results and preserve the discovered specification deviation.

This reporting-only wrapper does not import a model or read raw test data.
The v2 execution sources remain byte-for-byte locked to their run manifest.
"""
import csv
import json
import sys
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
OUT=HERE/'runs_v2'

def apply_disclosure():
    deviation_path=OUT/'audit'/'specification_deviation.json'
    if not deviation_path.exists():return
    deviation=json.loads(deviation_path.read_text(encoding='utf-8'))
    if deviation['algorithm_specification_compliance']:return
    verdict_path=OUT/'verdict.json'
    verdict=json.loads(verdict_path.read_text(encoding='utf-8'))
    verdict.setdefault('seven_criteria_verdict',verdict['verdict'])
    verdict.update(algorithm_specification_compliance=False,strict_requested_experiment_achieved=False,
        verdict='未完全符合指定算法规范；本轮完成且单次测试审计通过，但不能称原定严格裁定已完整完成',
        specification_deviation=deviation)
    aggregates=list(csv.DictReader((OUT/'aggregate_bootstrap.csv').open(encoding='utf-8')))
    dense=next(r for r in aggregates if r['scope']=='long_outage' and r['new']=='S4_Cluster_Full' and r['reference']=='S4_Dense_NoCluster')
    low,high=float(dense['ci_low']),float(dense['ci_high'])
    verdict.update(dense_point_estimate_conditions_pass=int(dense['wins'])>int(dense['cells'])/2 and float(dense['mean_relative_gain'])>0,
        dense_positive_ci_was_additional_prelocked_rule=True,dense_long_outage_gain_ci=[low,high])
    verdict_path.write_text(json.dumps(verdict,ensure_ascii=False,indent=2),encoding='utf-8')
    audit_path=OUT/'audit'/'final_consistency.json'
    audit=json.loads(audit_path.read_text(encoding='utf-8'))
    audit.update(algorithm_specification_compliance=False,strict_requested_experiment_achieved=False,
        specification_deviation_record='audit/specification_deviation.json',
        complete_means='Execution and mechanical consistency checks completed; not full requested algorithm compliance.')
    audit_path.write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    report_path=HERE/'新第四章_v2修正裁定报告.md'
    report=report_path.read_text(encoding='utf-8')
    marker='<!-- v2-specification-disclosure -->'
    if marker not in report:
        paragraphs=report.split('\n\n')
        note='''<!-- v2-specification-disclosure -->
> **算法规范符合性：未完全符合。** Dense 实际执行的权重为 `W_ij = g_i · Softmax(A_dense)_ij · g_j`（对角在 Softmax 前置为负无穷），比指定的 `g_i · Softmax(A_dense)_ij` 多了发送端 `g_j` 门控。这是实现偏差，发现时本轮测试已开始。为不以修复为由重评，完整保留锁定实现并执行到底；所有 Dense 数值仅代表此执行变体，不能当作指定公式的精确消融。下表七项指标照实计算，但即使数值通过，也不能抵消此规范偏差。12/12 严格单次测试是独立的执行事实，**不能称原定严格算法裁定已完整完成**。差异见 `runs_v2/audit/specification_deviation.json`，冻结源码哈希及权重保持不变。
'''
        paragraphs.insert(2,note.strip())
        report='\n\n'.join(paragraphs)
        report+='\n\n补充统计局限：汇总 Bootstrap 各单元独立重采样，未建模同一数据集不同场景共用 clean 序列带来的跨单元相关性；汇总 CI 仅在已述条件假设下解读。\n\n报告重导请使用 `export_report_v2.py`，它调用冻结的结果导出器后重新附加本规范偏差，仅读取已存评分、案例与审计，不产生测试推理。\n'
    # Preserve the sign and magnitude of the near-zero negative CI boundary.
    short_ci=f'[{100*low:+.2f}%, {100*high:+.2f}%]'
    precise_ci=f'[{100*low:+.6f}%, {100*high:+.6f}%]'
    report='\n'.join(line.replace(short_ci,precise_ci) if 'Dense' in line and '7/8' in line else line for line in report.splitlines())+'\n'
    reading_marker='<!-- v2-final-reading-notes -->'
    if reading_marker not in report:
        report+=f'''\n{reading_marker}

## 裁定精度与全部固定案例的负收益复核

相对实际 Dense 变体的长断连总体净增益为 {100*float(dense['mean_relative_gain']):+.6f}%，95% CI 为 **{precise_ci}**。下界严格为负，不能把显示为 −0.00% 当成零或正数。Dense 项的“汇总CI下界>0”是本轮启动前 config 中锁定的额外严格判据；原要求明确列出的多数单元胜出及正净收益这两个点估计条件均满足（7/8、正净益），但统计优势尚未达到这个额外判据。这里如实区分原要求中的点估计条件与本轮额外预锁定的CI判据，不把额外判据冒称为原文明示的阈值，也不在看到结果后更换既定门槛。

下面把全部四个固定案例的预测MSE相对降幅显式写出；负值表示 v2 Cluster 更差，包含 v1→v2 更差的案例。它们是既存 case_metrics.csv 的代数换算，不是第二次测试评估。

| dataset | origin | channel | v2 Cluster vs v1 Cluster | v2 Cluster vs v2 S3 | v2 Cluster vs executed Dense |
| --- | --- | --- | --- | --- | --- |
'''
        gains=[]
        for c in csv.DictReader((OUT/'case_metrics.csv').open(encoding='utf-8')):
            mse=float(c['s4_forecast_mse'])
            values=[1-mse/float(c[k+'_forecast_mse']) for k in ['v1_s4','s3','dense']]
            report+='| '+' | '.join([c['dataset'],c['origin'],c['channel']]+[f'{100*v:+.6f}%' for v in values])+' |\n'
            gains.append(dict(dataset=c['dataset'],origin=c['origin'],channel=c['channel'],gain_vs_v1=values[0],gain_vs_s3=values[1],gain_vs_executed_dense=values[2]))
        with (OUT/'case_gain_audit.csv').open('w',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(gains[0]));writer.writeheader();writer.writerows(gains)
    report_path.write_text(report,encoding='utf-8')
    print('Disclosed Dense specification deviation; no source, checkpoint or scored test changed.',flush=True)

def main():
    sys.path.insert(0,str(HERE/'v2'))
    from export_report import main as export
    export()
    apply_disclosure()

if __name__=='__main__':main()
