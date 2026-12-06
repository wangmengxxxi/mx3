"""Separate graph/overlap factorial and site-bootstrap audits; scores only."""
import json
import numpy as np
import pandas as pd
from registry import OUT,BASE,CANDIDATE,HARD,CAPACITY,key,write_json
from analysis import stats,holm,REPS

def factorial(a,cells):
    rows=[];details=[];effects={k:[] for k in ['subspace_hard_fault','subspace_soft_fault','overlap_with_subspace_fault','interaction_fault']};points={k:[] for k in effects}
    for cell in cells:
        d,s,seed=cell;values={};draws={}
        for label,model in [('H','M4_Cluster_Hard'),('S','M4_Cluster_Full'),('GH',HARD),('GS',CANDIDATE)]:
            tag=key(*cell,model);df=a.scores[(tag,'main')]
            values[label]=df.fault_se.sum()/df.fault_count.sum()
            draws[label]=a.draws(tag,'main','fault_mse',d,s)
        def compute(v):
            h,soft,gh,gs=[v[k] for k in ['H','S','GH','GS']]
            return dict(subspace_hard_fault=(h-gh)/h,subspace_soft_fault=(soft-gs)/soft,
                overlap_with_subspace_fault=(gh-gs)/gh,interaction_fault=((soft-gs)-(h-gh))/h)
        ep=compute(values);ed=compute(draws)
        for name in effects:
            points[name].append(ep[name]);effects[name].append(ed[name])
            details.append(dict(dataset=d,scenario=s,seed=seed,effect=name,**stats(ed[name],ep[name])))
    for name in effects:rows.append(dict(id=name,metric='fault_mse',cells=len(cells),**stats(np.mean(effects[name],axis=0),np.mean(points[name]))))
    for metric in ['mse','fault_mse']:rows.append(a.aggregate('capacity_'+metric,cells,CANDIDATE,CAPACITY,metric,family='structural_capacity'))
    holm(rows,6);pd.DataFrame(rows).to_csv(OUT/'structural6.csv',index=False)
    detail=pd.DataFrame(details);detail.to_csv(OUT/'factorial_details.csv',index=False)
    return rows,detail

def physical(a,cells):
    rows=[];differences=[]
    for cell in cells:
        if not cell[0].startswith('AQBeijing'):continue
        rng=np.random.default_rng(2021);sample=rng.integers(0,6,(REPS,6));counts=np.stack([(sample==i).sum(1) for i in range(6)],1)
        pairs=[(i,j) for i in range(6) for j in range(i)]
        weights=np.stack([counts[:,i]*counts[:,j] for i,j in pairs],1)
        valid=weights.sum(1)>0;bootstrap={};point={}
        for model in ['M4_Cluster_Full','M4_Cluster_Hard',CANDIDATE,HARD]:
            tag=key(*cell,model);directory=OUT if model in [CANDIDATE,HARD] else BASE/'runs'
            df=pd.read_csv(directory/'memberships'/f'{tag}.csv',index_col=0);u=df.iloc[:,:-1].to_numpy();dot=u@u.T
            names=[v.split('_',1) for v in df.index];stations=list(dict.fromkeys(v[0] for v in names));assert len(stations)==6
            ssum=[];dsum=[];scount=[];dcount=[]
            for i,j in pairs:
                left=[q for q,v in enumerate(names) if v[0]==stations[i]];right=[q for q,v in enumerate(names) if v[0]==stations[j]]
                same=[dot[x,y] for x in left for y in right if names[x][1]==names[y][1]]
                diff=[dot[x,y] for x in left for y in right if names[x][1]!=names[y][1]]
                ssum.append(sum(same));dsum.append(sum(diff));scount.append(len(same));dcount.append(len(diff))
            point[model]=sum(ssum)/sum(scount)-sum(dsum)/sum(dcount)
            w=weights[valid];dist=(w@ssum)/(w@scount)-(w@dsum)/(w@dcount);bootstrap[model]=dist
            lo,hi=np.quantile(dist,[.025,.975]);rows.append(dict(dataset=cell[0],scenario=cell[1],seed=cell[2],model=model,
                coupling_margin=point[model],ci_low=float(lo),ci_high=float(hi),valid_replicates=int(valid.sum()),invalid_single_station=int((~valid).sum()),same_station_pairs_excluded=True))
        for target,baseline in [(CANDIDATE,'M4_Cluster_Full'),(HARD,'M4_Cluster_Hard'),(CANDIDATE,HARD)]:
            dist=bootstrap[target]-bootstrap[baseline];lo,hi=np.quantile(dist,[.025,.975]);n=len(dist)
            p=min(1.,2*min((sum(dist<=0)+1)/(n+1),(sum(dist>=0)+1)/(n+1)))
            differences.append(dict(dataset=cell[0],scenario=cell[1],target=target,baseline=baseline,margin_difference=point[target]-point[baseline],
                ci_low=float(lo),ci_high=float(hi),p=float(p),valid_replicates=n,invalid_single_station=int((~valid).sum())))
    pd.DataFrame(differences).to_csv(OUT/'physical_margin_comparisons.csv',index=False)
    frame=pd.DataFrame(rows);frame.to_csv(OUT/'physical_site_bootstrap.csv',index=False);return frame
