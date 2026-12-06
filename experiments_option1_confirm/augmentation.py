import numpy as np
import torch
L=96

def augment(x,m,gap,slow_mu,slow_scale,boundary_x,boundary_gap,boundary_mu,boundary_scale,probability=.5):
    b,l,n=x.shape;hide=torch.zeros_like(m)
    eligible_all=m.any(1).cpu().numpy()
    for i in range(b):
        if np.random.random()>=probability:continue
        eligible=np.flatnonzero(eligible_all[i])
        if not len(eligible):continue
        channels=np.random.choice(eligible,min(len(eligible),np.random.randint(1,max(1,n//4)+1)),replace=False)
        for j in channels:
            size=np.random.randint(32,97);start=np.random.randint(0,L-size+1)
            hide[i,start:start+size,j]=True
    mm=m & ~hide
    times=torch.arange(l,device=x.device)[None,:,None].expand(b,l,n)
    idx=torch.where(mm,times+1,0).cummax(1).values
    affected=hide.any(1,keepdim=True);invalid=affected & ~mm
    def freeze(values,boundary):return torch.where(invalid,torch.cat([boundary,values],1).gather(1,idx),values)
    xx=freeze(x,boundary_x);mu=freeze(slow_mu,boundary_mu);scale=freeze(slow_scale,boundary_scale)
    gg=torch.where(idx>0,times+1-idx,boundary_gap+times+1).float()
    return xx,mm,gg,mu,scale
