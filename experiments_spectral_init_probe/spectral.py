"""Training-only spectral grouping changes P and no other model state."""
import random
import numpy as np
import torch
from sklearn.cluster import KMeans


def initialize_spectral(model, correlation, seed):
    py_state=random.getstate();np_state=np.random.get_state();torch_state=torch.get_rng_state()
    cuda_state=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    c=model.collab;before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    w=np.array(correlation,dtype=np.float64,copy=True);np.fill_diagonal(w,0)
    assert np.isfinite(w).all() and (w>=0).all()
    np.testing.assert_allclose(w,w.T,atol=1e-12,rtol=0)
    degree=w.sum(1);inverse=np.zeros_like(degree);np.divide(1,np.sqrt(degree),out=inverse,where=degree>0)
    normalized=inverse[:,None]*w*inverse[None,:]
    values,vectors=np.linalg.eigh(normalized);embedding=vectors[:,-c.k:].copy()
    # Fix eigenvector signs to make diagnostics stable; signs do not affect distances.
    for j in range(c.k):
        if embedding[np.argmax(np.abs(embedding[:,j])),j]<0:embedding[:,j]*=-1
    norms=np.linalg.norm(embedding,axis=1,keepdims=True)
    embedding=np.divide(embedding,norms,out=np.zeros_like(embedding),where=norms>0)
    labels=KMeans(n_clusters=c.k,n_init=20,max_iter=300,tol=1e-4,algorithm='lloyd',random_state=seed).fit_predict(embedding)
    assert len(np.unique(labels))==c.k,'Spectral KMeans produced empty cluster'
    order=sorted(range(c.k),key=lambda k:int(np.flatnonzero(labels==k)[0]))
    labels=np.array([{old:new for new,old in enumerate(order)}[int(k)] for k in labels])
    e=c.E.detach().cpu().numpy();prototypes=np.stack([e[labels==k].mean(0) for k in range(c.k)])
    assert np.isfinite(prototypes).all() and (np.linalg.norm(prototypes,axis=1)>0).all()
    with torch.no_grad():c.P.copy_(torch.as_tensor(prototypes,dtype=c.P.dtype,device=c.P.device))
    for k,v in model.state_dict().items():
        if k!='collab.P':assert torch.equal(v.detach().cpu(),before[k]),k
    assert random.getstate()==py_state
    now=np.random.get_state();assert now[0]==np_state[0] and np.array_equal(now[1],np_state[1]) and now[2:]==np_state[2:]
    assert torch.equal(torch_state,torch.get_rng_state())
    if cuda_state is not None:
        for a,b in zip(cuda_state,torch.cuda.get_rng_state_all()):assert torch.equal(a,b)
    u=c.memberships().detach().cpu().numpy()
    return dict(graph=w.tolist(),degrees=degree.tolist(),zero_degree_nodes=np.flatnonzero(degree==0).tolist(),
        eigenvalues=values.tolist(),spectral_embedding=embedding.tolist(),labels=labels.tolist(),
        group_sizes=np.bincount(labels,minlength=c.k).tolist(),original_prototypes=before['collab.P'].tolist(),
        prototypes=prototypes.tolist(),initial_memberships=u.tolist(),initial_gate=c.gamma.sigmoid().detach().cpu().tolist(),
        actual_primary_assignment=u.argmax(1).tolist(),assignment_agreement=float(np.mean(u.argmax(1)==labels)),
        changed_state_keys=['collab.P'],all_other_state_equal=True,rng_unchanged=True)
