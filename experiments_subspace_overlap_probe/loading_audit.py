"""Loading-coordinate audit from locked checkpoints; no predictive inference."""
import json
import numpy as np
import pandas as pd
import torch
from registry import OUT,CANDIDATE,HARD,CAPACITY

def loading_audit(a):
    rows=[];coordinates=[]
    for tag,tr in a.selections.items():
        if tr['model'] not in [CANDIDATE,HARD,CAPACITY]:continue
        state=torch.load(OUT/'cache'/f'{tag}.pt',map_location='cpu',weights_only=True)
        q=state['collab.loading_q'].numpy();b=2*np.tanh(q)
        ini=json.loads((OUT/'initialization'/f'{tag}.json').read_text(encoding='utf-8'));ib=np.array(ini['loading_b'])
        frame=pd.read_csv(OUT/'memberships'/f'{tag}.csv',index_col=0);u=frame.iloc[:,:-1].to_numpy()
        for c in range(u.shape[1]):
            mass=u[:,c].sum();weights=u[:,c]/mass if mass>0 else np.zeros(len(u));mean=weights@b[:,c]
            variance=weights@((b[:,c]-mean)**2) if mass>0 else None
            rows.append(dict(key=tag,model=tr['model'],dataset=tr['dataset'],scenario=tr['scenario'],seed=tr['seed'],cluster=c,
                membership_mass=mass,member_count=int((u[:,c]>0).sum()),weighted_coordinate_variance=variance,
                coordinate_update_rms=float(np.sqrt(np.mean((b[:,c]-ib[:,c])**2))),
                near_collapsed=bool(variance<1e-4) if variance is not None else None))
        for i,name in enumerate(frame.index):
            for c in range(u.shape[1]):coordinates.append(dict(key=tag,channel=name,cluster=c,initial_b=ib[i,c],final_b=b[i,c],final_q=q[i,c],membership=u[i,c]))
    pd.DataFrame(coordinates).to_csv(OUT/'all_loading_coordinates.csv',index=False)
    df=pd.DataFrame(rows);df.to_csv(OUT/'loading_summary.csv',index=False);return df
