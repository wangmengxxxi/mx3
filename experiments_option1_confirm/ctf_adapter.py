"""Official CTF weights/modules, per-sample masked tokens, corrected global readout."""
import torch
from torch import nn
from types import SimpleNamespace
from vendor.ctf import Model
from models import ForecastModel as OriginalForecast

class CTF(nn.Module):
    predict_causal=OriginalForecast.predict_causal
    def __init__(self,n,batch_size):
        super().__init__();self.kind='ChannelTokenFormer';self.collab=None
        cfg=SimpleNamespace(task_name='long_term_forecast',features='M',seq_len=96,pred_len=96,
            enc_in=n,use_norm=True,patch_lens=[16]*n,sampling_periods=[1]*n,d_model=128,
            d_ff=256,n_heads=4,e_layers=2,num_global_tokens=1,keep_prob=.8,
            dropout=.1,activation='gelu',factor=1,batch_size=batch_size)
        self.net=Model(cfg);self.n=n
        self.net.channel_wise_patch_embedding._printed_missing_notice=True
        ids=torch.arange(n).repeat_interleave(7);glob=(torch.arange(n*7)%7)==6
        # Official pattern: all queries -> own patches; only global queries -> other globals.
        allowed=(ids[:,None]==ids[None,:]) & ~glob[None,:]
        allowed|=glob[:,None]&glob[None,:]&(ids[:,None]!=ids[None,:])
        self.register_buffer('allowed',allowed)
    def forward(self,x,m,*unused):
        b,l,n=x.shape;embed=self.net.channel_wise_patch_embedding
        # Preserve official normalization (including zero-coded missing observations).
        means=x.mean(1,keepdim=True).detach()
        std=torch.sqrt(x.var(1,keepdim=True,unbiased=False)+1e-5)
        xx=(x-means)/std
        patches=xx.transpose(1,2).reshape(b,n,6,16)
        keep=m.transpose(1,2).reshape(b,n,6,16).any(-1)
        if self.training:
            draw=torch.rand(1,n,6,device=x.device)<=.8;draw[:,:,-1]=True
            keep=keep & draw
        empty=~keep.any(-1)
        fallback=torch.zeros_like(keep);fallback[:,:,0]=empty
        keep=keep|fallback
        patches=torch.where(fallback[...,None],torch.zeros_like(patches),patches)
        rank=(keep.long().cumsum(-1)-1).clamp_min(0)
        tokens=embed.embedding_dict['pl16'](patches)+embed.position_embedding.pe[0][rank]
        glb=embed.glb_tokens[:,None].expand(b,n,1,128)
        tokens=torch.cat([tokens,glb],2)
        tokens=tokens+embed.channel_embedding(torch.arange(n,device=x.device))[None,:,None,:]
        tokens=tokens.reshape(b,n*7,128)
        key_valid=torch.cat([keep,torch.ones(b,n,1,dtype=torch.bool,device=x.device)],-1).reshape(b,n*7)
        mask=~(self.allowed[None,None] & key_valid[:,None,None,:])
        for layer in self.net.encoder.layers:
            a,_=layer.self_attention(tokens,tokens,tokens,attn_mask=mask)
            tokens=layer.norm1(tokens+a)
            y=layer.dropout(layer.activation(layer.conv1(tokens.transpose(-1,1))))
            y=layer.dropout(layer.conv2(y).transpose(-1,1))
            tokens=layer.norm2(tokens+y)
        tokens=self.net.encoder.norm(tokens)
        globals_=tokens.reshape(b,n,7,128)[:,:,6,:]
        y=self.net.head(globals_,n,num_global_tokens=1)*std+means
        return y,None,None,y.new_zeros(()),None,x

    def reference_single(self,x,m):
        """Official singleton implementation with ONLY approved global-readout correction."""
        assert len(x)==1 and not self.training
        means=x.mean(1,keepdim=True).detach();std=torch.sqrt(x.var(1,keepdim=True,unbiased=False)+1e-5)
        tokens,counts,n=self.net.channel_wise_patch_embedding(((x-means)/std).permute(0,2,1),.8,m)
        enc,lengths=self.net.encoder(tokens,counts,n)
        indices=[];offset=0
        for p in counts:indices.append(offset+p);offset+=p+1
        y=self.net.head(enc[:,indices],n,num_global_tokens=1)
        return y*std+means
