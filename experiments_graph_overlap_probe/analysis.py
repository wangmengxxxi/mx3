"""Model-free analysis of locked confirmation scores and fixed-epoch diagnostics."""
import json,time,math,hashlib
import numpy as np
import pandas as pd
from registry import HERE,OUT,BASE,CANDIDATE,key,matrix,primary_family,digest,write_json
REPS=10000
METRICS={'mse':('se','count'),'mae':('ae','count'),'fault_mse':('fault_se','fault_count'),'healthy_mse':('healthy_se','healthy_count'),'reconstruction_mse':('rec_se','rec_count')}
M0='M0_DUET_ffill';M1='M1_Ch3_Clip';M2='M2_Ch3_SlowBase';M4='M4_Cluster_Full';B2='B2_Fair_MaskAug';B3='B3_CrossRidge_DUET'
def stats(draws,point):
    finite=np.asarray(draws)[np.isfinite(draws)];good=len(finite)==REPS
    if not good:return dict(gain=float(point) if np.isfinite(point) else None,ci_low=None,ci_high=None,p=None,valid_replicates=len(finite))
    lo,hi=np.quantile(finite,[.025,.975]);p=min(1.,2*min((np.sum(finite<=0)+1)/(REPS+1),(np.sum(finite>=0)+1)/(REPS+1)))
    return dict(gain=float(point),ci_low=float(lo),ci_high=float(hi),p=float(p),valid_replicates=REPS)
def holm(rows,declared_count=None):
    valid=sorted([r for r in rows if r.get('p') is not None],key=lambda r:r['p']);count=declared_count or len(valid);running=0.
    for i,r in enumerate(valid):
        running=max(running,min(1.,r['p']*(count-i)));r['p_holm']=running
        r['significant_positive']=bool(running<.05 and r['ci_low']>0)
    for r in rows:r.setdefault('p_holm',None);r.setdefault('significant_positive',False)
def mdtable(df):
    if df.empty:return '暂无完整结果。\n'
    def fmt(x):
        if x is None or isinstance(x,(float,np.floating)) and not np.isfinite(x):return '—'
        if isinstance(x,(float,np.floating)):return f'{x:.6f}'
        return str(x).replace('|','／').replace('\n',' ')
    return '| '+' | '.join(map(str,df.columns))+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(fmt(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))+'\n'
def export_table(name,df):
    df.to_csv(OUT/'tables'/f'{name}.csv',index=False)
    def escape(x):
        if x is None or isinstance(x,(float,np.floating)) and not np.isfinite(x):return '--'
        s=f'{x:.6f}' if isinstance(x,(float,np.floating)) else str(x)
        for a,b in [('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#')]:s=s.replace(a,b)
        return s.replace('±',r'$\pm$')
    tex='% UTF-8; include with booktabs and a Chinese-capable LaTeX setup.\n'
    tex+=r'\begin{tabular}{'+'l'*len(df.columns)+'}\n'+r'\toprule'+'\n'
    tex+=' & '.join(escape(c) for c in df.columns)+r' \\'+'\n'+r'\midrule'+'\n'
    for row in df.itertuples(index=False,name=None):tex+=' & '.join(escape(v) for v in row)+r' \\'+'\n'
    tex+=r'\bottomrule'+'\n'+r'\end{tabular}'+'\n';(OUT/'tables'/f'{name}.tex').write_text(tex,encoding='utf-8')

class Analysis:
    def __init__(self,include_new=True):
        self.scores={};self.selections={};self.records=[];self.diagnostics=[];self.index_cache={};self.draw_cache={};self.pair_cache={};self.exploratory=[]
        sources=[(BASE/'runs',json.loads((BASE/'runs/matrix.json').read_text(encoding='utf-8')))]
        if include_new:sources.append((OUT,matrix()))
        for directory,tasks in sources:
            for tag,job in tasks.items():
                te=json.loads((directory/'registry'/f'{tag}.test.json').read_text(encoding='utf-8'))
                tr=json.loads((directory/'registry'/f'{tag}.train.json').read_text(encoding='utf-8'))
                assert te['status']=='complete' and te['test_passes']==tr['train_count']==1
                sp=directory/'scores'/f'{tag}.csv';assert digest(sp)==te['score_sha256']
                self.scores[(tag,'main')]=pd.read_csv(sp);self.selections[tag]=tr;self.records.append({**tr,**te['metrics']})
                if te.get('diagnostic_result'):
                    dp=directory/'diagnostics'/f'{tag}.csv';assert digest(dp)==te['diagnostic_result']['score_sha256']
                    self.scores[(tag,'epoch4')]=pd.read_csv(dp);self.diagnostics.append(te['diagnostic_result']['metrics'])
        self.frame=pd.DataFrame(self.records)
    def idx(self,d,s,origins):
        ident=(d,s)
        if ident not in self.index_cache:
            path=BASE/'runs/audit'/f'{d}__{s}.bootstrap_indices.npz'
            saved=np.load(path);idx=saved['indices'];assert idx.shape[0]==REPS
            self.index_cache[ident]=(saved['origins'],idx)
        original,idx=self.index_cache[ident];np.testing.assert_array_equal(original,origins);return idx
    def draws(self,tag,variant,metric,d,s):
        ident=(tag,variant,metric)
        if ident not in self.draw_cache:
            df=self.scores[(tag,variant)];num,den=METRICS[metric];idx=self.idx(d,s,df.origin.to_numpy())
            # Bounded blocks keep the temporary arrays modest at 10,000 replicates.
            result=[];nv=df[num].to_numpy();dv=df[den].to_numpy()
            for part in np.array_split(idx,20):
                n=nv[part].sum(1);c=dv[part].sum(1);result.append(np.divide(n,c,out=np.full(len(part),np.nan),where=c>0))
            self.draw_cache[ident]=np.concatenate(result)
        return self.draw_cache[ident]
    def pair(self,cell,target,base,metric,variant='main',family='detail',record=True):
        d,s,seed=cell;ta=key(d,s,seed,target);ba=key(d,s,seed,base);cache=(tuple(cell),target,base,metric,variant)
        if (ta,variant) not in self.scores or (ba,variant) not in self.scores:return None
        if cache not in self.pair_cache:
            a=self.scores[(ta,variant)];b=self.scores[(ba,variant)];np.testing.assert_array_equal(a.origin,b.origin)
            av=self.draws(ta,variant,metric,d,s);bv=self.draws(ba,variant,metric,d,s)
            draws=np.divide(bv-av,bv,out=np.full(REPS,np.nan),where=bv>0)
            num,den=METRICS[metric];am=a[num].sum()/a[den].sum() if a[den].sum()>0 else np.nan;bm=b[num].sum()/b[den].sum() if b[den].sum()>0 else np.nan
            point=1-am/bm if bm>0 else np.nan
            row=dict(dataset=d,scenario=s,seed=seed,target=target,baseline=base,metric=metric,variant=variant,**stats(draws,point))
            self.pair_cache[cache]=(row,draws)
        row,draws=self.pair_cache[cache]
        if record:
            entry=dict(**row,family=family)
            identity=(family,cache)
            if not hasattr(self,'recorded'):self.recorded=set()
            if identity not in self.recorded:self.exploratory.append(entry);self.recorded.add(identity)
        return row,draws
    def aggregate(self,id,cells,target,base,metric,variant='main',family='detail'):
        pairs=[self.pair(c,target,base,metric,variant,family) for c in cells]
        ready=all(p is not None and p[0]['gain'] is not None for p in pairs)
        row=dict(id=id,target=target,baseline=base,metric=metric,variant=variant,cells=len(cells),available=sum(p is not None for p in pairs))
        if not ready:return dict(**row,gain=None,ci_low=None,ci_high=None,p=None,wins=None,valid_replicates=0)
        return dict(**row,wins=sum(p[0]['gain']>0 for p in pairs),**stats(np.stack([p[1] for p in pairs]).mean(0),np.mean([p[0]['gain'] for p in pairs])))
