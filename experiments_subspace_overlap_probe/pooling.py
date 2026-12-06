"""Mask-aware leave-one-out affine subspace or matched-capacity pooling."""
import torch

def aggregate_with_coordinate(peer,m,h,den,numerator,coordinate,mode):
    original=numerator/(den.unsqueeze(-1)+1e-5)
    if mode=='capacity':
        relation=torch.exp(coordinate[:,None,:]*coordinate[None,:,:])
        weighted=peer*relation
        support=torch.einsum('ijk,blj->blik',weighted,m.to(h.dtype))
        num=torch.einsum('ijk,blj,bljd->blikd',weighted,m.to(h.dtype),h)
        safe=torch.where(support>0,support,torch.ones_like(support))
        result=(num/safe.unsqueeze(-1))*(den/(den+1e-5)).unsqueeze(-1)
        return torch.where((support>0).unsqueeze(-1),result,torch.zeros_like(result))
    assert mode=='subspace'
    safe=torch.where(den>0,den,torch.ones_like(den))
    mean=numerator/safe.unsqueeze(-1)
    coord_mean=torch.einsum('ijk,jk,blj->blik',peer,coordinate,m.to(h.dtype))/safe
    second=torch.einsum('ijk,jk,blj->blik',peer,coordinate.square(),m.to(h.dtype))/safe
    variance=(second-coord_mean.square()).clamp_min(0)
    cross=torch.einsum('ijk,jk,blj,bljd->blikd',peer,coordinate,m.to(h.dtype),h)/safe.unsqueeze(-1)
    covariance=cross-coord_mean.unsqueeze(-1)*mean
    fitted=mean+(coordinate[None,None,:,:]-coord_mean).unsqueeze(-1)*covariance/(variance+.1).unsqueeze(-1)
    result=fitted*(den/(den+1e-5)).unsqueeze(-1)
    count=torch.einsum('ijk,blj->blik',(peer.detach()>0).to(h.dtype),m.to(h.dtype))
    return torch.where((count>=2).unsqueeze(-1),result,original)
