"""Read-only score analysis. Never loads a forecasting model or invokes inference."""
import os,sys
sys.dont_write_bytecode=True
os.environ.setdefault('MPLCONFIGDIR',str(__import__('pathlib').Path(__file__).resolve().parent/'runs/mpl_cache'))
import json,hashlib
import numpy as np
import pandas as pd
from registry import *
REPS=10000
METRICS={'mse':('se','count'),'fault_mse':('fault_se','fault_count'),'healthy_mse':('healthy_se','healthy_count')}
MODELS=['M2_Ch3_SlowBase','old:M4_Cluster_Full','M4_Dense_Exact','M4_Cluster_Hard','M4_Cluster_Full']
def table(frame):
    def fmt(v):
        if v is None or isinstance(v,(float,np.floating)) and not np.isfinite(v):return '—'
        if isinstance(v,(float,np.floating)):return f'{v:.6f}'
        return str(v).replace('|','／').replace('\n',' ')
    return '| '+' | '.join(map(str,frame.columns))+' |\n| '+' | '.join(['---']*len(frame.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in frame.itertuples(index=False,name=None))+'\n'
class Analysis:
    def __init__(self):
        self.frames={};self.draw_cache={};self.index={};self.records=[];self.diagnostics=[];self.hashes={}
        for cell in ALLCELLS:
            for model in MODELS:
                old=model.startswith('old:');kind=model.removeprefix('old:');tag=key(*cell,kind)
                directory=BASE/'runs' if old or kind=='M2_Ch3_SlowBase' and not(cell[0]=='AQBeijing66' and cell[2]!=2021) else OUT
                tp=directory/'registry'/f'{tag}.test.json'
                if not tp.exists():
                    assert old and cell[0]=='AQBeijing66' and cell[2]!=2021 or kind=='M4_Cluster_Hard' and cell not in STRUCTURE,(cell,model)
                    continue
                tr=json.loads((directory/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'));te=json.loads(tp.read_text(encoding='utf-8'))
                assert tr['status']=='locked' and te['status']=='complete' and tr['train_count']==te['test_passes']==1
                sp=directory/'scores'/f'{tag}.csv';assert digest(sp)==te['score_sha256']
                cp=directory/'cache'/f'{tag}.pt';assert digest(cp)==tr['checkpoint_sha256']
                ch=directory/'scores'/f'{tag}.channels.csv';assert digest(ch)==te['channel_score_sha256']
                self.hashes[str(sp.relative_to(ROOT))]=te['score_sha256'];self.hashes[str(cp.relative_to(ROOT))]=tr['checkpoint_sha256']
                df=pd.read_csv(sp);self.frames[(cell,model)]=df
                metrics={m:float(df[num].sum()/df[den].sum()) for m,(num,den) in METRICS.items()}
                for m,v in metrics.items():assert abs(v-te['metrics'][m])<1e-10
                self.records.append(dict(dataset=cell[0],scenario=cell[1],seed=cell[2],model=model,**metrics,best_epoch=tr['best_epoch'],selected_stage=tr['selected_stage'],best_val_mae=tr['best_validation_mae'],train_seconds=tr['train_seconds']))
                if directory==OUT and kind.startswith('M4'):
                    dr=te['diagnostic_result'];dp=OUT/'diagnostics'/f'{tag}.csv';assert digest(dp)==dr['score_sha256']
                    assert tr['stage2_restored_state_sha256']==tr['diagnostic_state_sha256']
                    assert tr['initial_base_sha256']==tr['stage1_base_sha256']
                    self.diagnostics.append(dict(dataset=cell[0],scenario=cell[1],seed=cell[2],model=model,stage1_best_epoch=tr['stage1_best_epoch'],selected_epoch=tr['best_epoch'],selected_stage=tr['selected_stage'],stage1_mse=dr['metrics']['mse'],selected_mse=metrics['mse'],stage1_fault_mse=dr['metrics']['fault_mse'],selected_fault_mse=metrics['fault_mse'],stage1_healthy_mse=dr['metrics']['healthy_mse'],selected_healthy_mse=metrics['healthy_mse']))
        self.frame=pd.DataFrame(self.records)
    def indices(self,cell,origins):
        ident=cell[:2]
        if ident not in self.index:
            stride=int(np.diff(origins)[0]);assert np.all(np.diff(origins)==stride) and 384%stride==0
            block=384//stride;n=len(origins);seed=7042026+int.from_bytes(hashlib.sha256('__'.join(ident).encode()).digest()[:4],'little')
            rng=np.random.default_rng(seed);starts=rng.integers(0,n,size=(REPS,int(np.ceil(n/block))))
            idx=((starts[:,:,None]+np.arange(block))%n).reshape(REPS,-1)[:,:n].astype(np.int32)
            path=OUT/'audit'/f'{ident[0]}__{ident[1]}.bootstrap_indices.npz';np.savez_compressed(path,origins=origins,indices=idx)
            self.index[ident]=(origins,idx);self.hashes[str(path.relative_to(ROOT))]=digest(path)
        old,idx=self.index[ident];np.testing.assert_array_equal(old,origins);return idx
    def values(self,cell,model,metric):
        ident=(cell,model,metric)
        if ident not in self.draw_cache:
            df=self.frames[(cell,model)];num,den=METRICS[metric];n=df[num].to_numpy();d=df[den].to_numpy();idx=self.indices(cell,df.origin.to_numpy())
            draws=np.concatenate([n[i].sum(1)/d[i].sum(1) for i in np.array_split(idx,40)])
            assert len(draws)==REPS and np.isfinite(draws).all()
            self.draw_cache[ident]=(float(n.sum()/d.sum()),draws)
        return self.draw_cache[ident]
    def compare(self,id,cells,baseline,metric,threshold=0.,alternative='less',target='M4_Cluster_Full'):
        rel=[];diff=[];rp=[];dp=[]
        for cell in cells:
            np.testing.assert_array_equal(self.frames[(cell,target)].origin,self.frames[(cell,baseline)].origin)
            a,aa=self.values(cell,target,metric);b,bb=self.values(cell,baseline,metric)
            rel.append(aa/bb-1);diff.append(aa-bb);rp.append(a/b-1);dp.append(a-b)
        r=np.mean(rel,axis=0);d=np.mean(diff,axis=0);p=float((np.sum(r>=threshold)+1)/(REPS+1))
        if alternative=='two-sided':p=min(1.,2*min(p,float((np.sum(r<=threshold)+1)/(REPS+1))))
        lo,hi=np.quantile(r,[.025,.975]);dl,dh=np.quantile(d,[.025,.975])
        return dict(id=id,cells=len(cells),target=target,baseline=baseline,metric=metric,threshold=threshold,alternative=alternative,
                    relative_change=float(np.mean(rp)),relative_ci_low=float(lo),relative_ci_high=float(hi),difference=float(np.mean(dp)),difference_ci_low=float(dl),difference_ci_high=float(dh),p=p,valid_replicates=REPS,wins=sum(v<0 for v in dp))
def holm(rows):
    running=0.
    for i,row in enumerate(sorted(rows,key=lambda r:r['p'])):
        running=max(running,min(1.,(len(rows)-i)*row['p']));row['p_holm']=running
        row['passes']=bool(running<.05 and (row['relative_change']<row['threshold'] if row['alternative']=='less' else True))
def structure():
    rows=[]
    for cell in STRUCTURE:
        for model in ['M4_Cluster_Hard','M4_Cluster_Full']:
            tag=key(*cell,model);df=pd.read_csv(OUT/'memberships'/f'{tag}.csv',index_col=0);u=df.iloc[:,:-1].to_numpy();active=int((u.sum(0)>0).sum());k=u.shape[1];margin=None
            if cell[0].startswith('AQBeijing'):
                names=[v.split('_',1) for v in df.index];dot=u@u.T;same=[];different=[]
                for i in range(len(names)):
                    for j in range(i):
                        if names[i][0]!=names[j][0]:(same if names[i][1]==names[j][1] else different).append(dot[i,j])
                margin=float(np.mean(same)-np.mean(different))
            rows.append(dict(dataset=cell[0],scenario=cell[1],model=model,active_clusters=active,dead_clusters=k-active,total_clusters=k,coupling_margin=margin))
    return pd.DataFrame(rows)
def main():
    assert json.loads((OUT/'runtime.json').read_text(encoding='utf-8'))['complete']
    assert source_manifest()==json.loads((OUT/'audit/source_lock.json').read_text(encoding='utf-8'))
    a=Analysis();rows=[a.compare(**h) for h in primary_family()];holm(rows)
    pd.DataFrame(rows).to_csv(OUT/'primary9.csv',index=False);write_json(OUT/'primary9.json',rows)
    a.frame.to_csv(OUT/'tables/all_metrics.csv',index=False);pd.DataFrame(a.diagnostics).to_csv(OUT/'tables/stage_diagnostics.csv',index=False)
    detail=[]
    for cell in ALLCELLS:
        for baseline in ['M2_Ch3_SlowBase','M4_Dense_Exact','M4_Cluster_Hard','old:M4_Cluster_Full']:
            if (cell,baseline) not in a.frames:continue
            for metric in METRICS:detail.append(a.compare('__'.join(map(str,cell))+'_'+baseline+'_'+metric,[cell],baseline,metric))
    pd.DataFrame(detail).to_csv(OUT/'tables/descriptive_pairs.csv',index=False)
    st=structure();st.to_csv(OUT/'tables/structure.csv',index=False)
    write_json(OUT/'audit/analysis_inputs.json',a.hashes)
    from report import render
    render(a,rows,st)
if __name__=='__main__':main()
