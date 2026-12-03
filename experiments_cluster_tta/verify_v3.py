"""Post-run mutation audit on trained cached bases; no scoring or model selection."""
import copy
import json
import torch
from core import SEED
from core_v3 import OnlineV3,encode,feedback
from run_probe import load
from run_v3_cached_tta import CELLS,OUT,V2,model,centers,sha

def main():
    torch.set_num_threads(2);device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    conf=json.loads((OUT/'logs'/'run_config.json').read_text())
    lock=json.loads((OUT/'logs'/'selection_lock.json').read_text())
    assert 'completed_utc' in conf
    results=[]
    for dataset,scenario in CELLS:
        d=load(dataset,scenario,device);n=len(d['columns']);t=d['val_end']+300
        b=model(dataset,scenario,'S3_Base',n,device);c=centers(dataset,scenario,device)
        choice=next(r for r in lock['selections'] if r['dataset']==dataset and r['scenario']==scenario
                    and r['model']=='TTA_Cluster_Full')
        torch.manual_seed(SEED)
        arm=OnlineV3(512,n,c,'TTA_Cluster_Full',choice['lr'],choice['anchor_global'])
        a,z=copy.deepcopy(arm),copy.deepcopy(arm)
        changed=d['obs'].clone();changed[t:]=99999
        mm=d['mask'].clone();mm[t:]=~mm[t:]
        for now in (t-24,t):
            starts=[now-96-24*i for i in range(6)]+[now-24,now]
            first={s:encode(b,d['obs'][:s],d['mask'][:s],s) for s in starts}
            second={s:encode(b,changed[:s],mm[:s],s) for s in starts}
            a.update(feedback(d['obs'][:now],d['mask'][:now],now,first))
            z.update(feedback(changed[:now],mm[:now],now,second))
            p,_=a.predict(first[now]);q,_=z.predict(second[now])
        assert torch.equal(p.contiguous().view(torch.uint8),q.contiguous().view(torch.uint8))
        assert float((p-q).abs().max())==0
        assert all(torch.equal(p.detach().contiguous().view(torch.uint8),q.detach().contiguous().view(torch.uint8))
                   for p,q in zip(a.cal.parameters(),z.cal.parameters()))
        results.append(dict(dataset=dataset,scenario=scenario,t=t,max_abs_error=0.0,parameters_byte_equal=True))
    assert all(sha(V2/'cache'/name)==digest for name,digest in conf['weight_sha256'].items())
    (OUT/'logs'/'trained_causality.json').write_text(json.dumps(dict(passed=True,cells=results,
        all_18_weights_unchanged=True,scored_test_repetitions=0),indent=2))
    print('Six cached-backbone mutation audits passed; all 18 weights unchanged')

if __name__=='__main__':main()
