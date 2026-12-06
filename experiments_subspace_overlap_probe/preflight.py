import sys,os
sys.dont_write_bytecode=True
import json,copy
import numpy as np
import pandas as pd
from registry import HERE,BASE,OUT,CANDIDATE,HARD,CAPACITY,key,write_json
from analysis import Analysis
from report import structure,candidate_criteria,recommendation,STRUCT
from graph_analysis import factorial

def main():
 a=Analysis(include_new=False);st,*_=structure(a)
 op,ov,_=candidate_criteria(a,st,'M4_Cluster_Full')
 saved=pd.read_csv(BASE/'runs/primary_tests.csv').set_index('id')
 for r in op:
  for c in ['gain','ci_low','ci_high','p','p_holm']:assert np.isclose(r[c],saved.loc[r['id'],c],rtol=1e-10,atol=1e-12)
 assert [r['passed'] for r in ov]==[r['passed'] for r in json.loads((BASE/'runs/verdict.json').read_text(encoding='utf-8'))['criteria']]
 for (tag,variant),df in list(a.scores.items()):
  for old,new in [('M4_Cluster_Full',CANDIDATE),('M4_Cluster_Hard',HARD),('M4_Cluster_Full',CAPACITY)]:
   if tag.endswith(old):
    newtag=tag[:-len(old)]+new;a.scores[(newtag,variant)]=df
    a.selections[newtag]={**a.selections[tag],'key':newtag,'model':new}
 for old,new in [('M4_Cluster_Full',CANDIDATE),('M4_Cluster_Hard',HARD),('M4_Cluster_Full',CAPACITY)]:
  extra=st[st.model==old].copy();extra['key']=extra.key.str.replace(old,new,regex=False);extra['model']=new;st=pd.concat([st,extra])
 cp,cv,_=candidate_criteria(a,st,CANDIDATE);assert [r['passed'] for r in cv]==[r['passed'] for r in ov]
 rows,_=factorial(a,STRUCT)
 for r in rows:
  if r['id']!='overlap_with_subspace_fault':assert r['gain']==r['ci_low']==r['ci_high']==0
 def r(v):return {'gain':v}
 assert recommendation(r(.01),r(0),r(0),[r(.01)])=='值得考虑采用'
 assert recommendation(r(.009),r(0),r(-.01),[r(.01)])=='差异有限或存在权衡'
 assert recommendation(r(.03),r(-.011),r(0),[r(.01)])=='不建议替换'
 assert recommendation(r(.03),r(0),r(0),[r(0)])=='不建议替换'
 # These outputs are explicitly synthetic aliases, never formal candidate results.
 for name in ['structural6.csv','factorial_details.csv']:
  (OUT/name).replace(OUT/'audit'/('preflight_alias_'+name))
 write_json(OUT/'audit/report_preflight.json',dict(all_passed=True,original15_reproduced=True,original_K_verdict_reproduced=True,
  synthetic_candidate_alias_used=True,factorial_zero_effects=True,recommendation_boundaries_passed=True,inference_performed=False))
 print('REPORT_PREFLIGHT_PASSED',flush=True)
if __name__=='__main__':main()
