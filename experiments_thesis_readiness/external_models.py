"""Original library models, exact user-specified constructor arguments."""
from types import SimpleNamespace
import importlib
import torch
from torch import nn
from models import ROOT

EXTERNAL=['DLinear','PatchTST','iTransformer','Crossformer']
def external_config(kind,n,horizon):
    cfg=dict(task_name='long_term_forecast',seq_len=96,pred_len=horizon,enc_in=n,dropout=.1)
    if kind=='DLinear':cfg.update(moving_avg=25)
    else:
        cfg.update(d_model=256,n_heads=8,e_layers=2,d_ff=512,factor=3)
        # Explicitly authorized by user: required by this repository's TSA layer.
        if kind=='Crossformer':cfg.update(n_heads=4,seg_len=12,win_size=2,output_attention=False)
        else:cfg.update(activation='gelu',output_attention=False)
        if kind=='PatchTST':cfg.update(patch_len=16,stride=8)
        if kind=='iTransformer':cfg.update(embed='timeF',freq='h')
    return SimpleNamespace(**cfg)

class ExternalModel(nn.Module):
    def __init__(self,kind,n,horizon):
        super().__init__();self.kind=kind;self.horizon=horizon;self.n=n;self.collab=None
        cls=getattr(importlib.import_module('ts_benchmark.baselines.time_series_library.models.'+kind),kind)
        self.config=external_config(kind,n,horizon)
        self.net=cls(self.config,individual=False) if kind=='DLinear' else cls(self.config)
    def forward(self,x,*unused):
        y=self.net(x,None,None,None)
        assert y.shape==(len(x),self.horizon,self.n),y.shape
        return y,None,None,y.new_zeros(()),None,x
    def predict_causal(self,*args):
        assert not self.training
        return self(*args)
