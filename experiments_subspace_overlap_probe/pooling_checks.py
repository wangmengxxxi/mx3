"""Meaningful reference-solver, edge-case, and gradient checks on the real pooling function."""
import torch
from pooling import aggregate_with_coordinate

def check_pooling():
    gen=torch.Generator().manual_seed(23);dtype=torch.float64;n=6;k=3
    h=torch.randn(2,5,n,4,generator=gen,dtype=dtype,requires_grad=True)
    logits=torch.randn(n,k,generator=gen,dtype=dtype,requires_grad=True);u=logits.softmax(-1)
    q=torch.randn(n,k,generator=gen,dtype=dtype,requires_grad=True);b=2*q.tanh()
    m=torch.rand(2,5,n,generator=gen)>.3
    peer=u[None,:,:]*(~torch.eye(n,dtype=torch.bool))[:,:,None]
    def calc(values,mask,coord,mode):
        den=torch.einsum('ijk,blj->blik',peer,mask.to(dtype))
        num=torch.einsum('ijk,blj,bljd->blikd',peer,mask.to(dtype),values)
        return aggregate_with_coordinate(peer,mask,values,den,num,coord,mode),num/(den[...,None]+1e-5)
    z,orig=calc(h,m,b,'subspace');err=0.
    for batch in range(2):
      for t in range(5):
       for i in range(n):
        for c in range(k):
         w=peer[i,:,c]*m[batch,t].to(dtype);total=w.sum()
         if (w>0).sum()<2:ref=orig[batch,t,i,c]
         else:
          a=torch.stack([torch.ones(n,dtype=dtype),b[:,c]],1)
          gram=a.T@(w[:,None]*a)/total+torch.diag(torch.tensor([0.,.1],dtype=dtype))
          rhs=a.T@(w[:,None]*h[batch,t])/total
          ref=torch.stack([torch.ones((),dtype=dtype),b[i,c]])@torch.linalg.solve(gram,rhs)*total/(total+1e-5)
         err=max(err,(z[batch,t,i,c]-ref).abs().max().item())
    assert err<1e-10
    for mode in ['subspace','capacity']:
        zero,baseline=calc(h,m,torch.zeros_like(b),mode);torch.testing.assert_close(zero,baseline,rtol=1e-12,atol=1e-12)
        same,_=calc(h,m,torch.ones_like(b)*.7,mode);torch.testing.assert_close(same,baseline,rtol=1e-12,atol=1e-12)
        empty=m.clone().zero_();ez,_=calc(h,empty,b,mode);assert torch.equal(ez,torch.zeros_like(ez))
        one=empty.clone();one[:,:,0]=True;oz,ob=calc(h,one,b,mode);torch.testing.assert_close(oz,ob,rtol=1e-12,atol=1e-12)
        # Invalid target encoding has zero direct influence on its own aggregate.
        masked=m.clone();masked[:,:,2]=False;before,_=calc(h,masked,b,mode);changed=h.clone();changed[:,:,2]=99999
        after,_=calc(changed,masked,b,mode);torch.testing.assert_close(before[:,:,2],after[:,:,2],rtol=0,atol=0)
        out,_=calc(h,m,b,mode);grads=torch.autograd.grad(out.square().mean(),(q,logits,h),retain_graph=True)
        assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grads)
    assert torch.autograd.gradcheck(lambda coord:calc(h.detach(),m,coord,'subspace')[0],(b.detach().requires_grad_(),),fast_mode=True)
    return dict(reference_solver_max_error=err,empty_single_constant_coordinates=True,leave_one_out=True,gradient_check=True)
