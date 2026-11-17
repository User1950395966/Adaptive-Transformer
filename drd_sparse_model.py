"""Fixed DRD-Sparse component used only at decoder_level2.0.attn."""
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from common import build_model, load_checkpoint

LAYER='decoder_level2.0.attn'

class DRDAttention(nn.Module):
    def __init__(self, old, mode='d', retain_k=6, disable_sparse=False):
        super().__init__()
        # Keep the original parameter names so the frozen AST-v2 state remains auditable.
        for name in ('num_heads','temperature','qkv','qkv_dwconv','project_out','relu','att_ca'):
            setattr(self,name,getattr(old,name))
        self.mode=mode; self.retain_k=int(retain_k); self.disable_sparse=bool(disable_sparse)
        dim=self.qkv.in_channels
        self.router=nn.Conv2d(dim,2,1,bias=True)
        self.comp3=nn.Conv2d(dim,dim,3,padding=1,groups=dim,bias=False)
        self.comp5=nn.Conv2d(dim,dim,5,padding=2,groups=dim,bias=False)
        self.sparse_proj=nn.Conv2d(dim,dim,1,bias=False)
        self.output_proj=nn.Conv2d(dim,dim,1,bias=False)
        nn.init.zeros_(self.output_proj.weight)
        self.epsilon=1e-6
        self.disable_component=False
        self.route_override=None
        self.last_gate=None

    def _disagreement(self, dense, v, h, w):
        inds=torch.topk(dense,k=min(self.retain_k,dense.shape[-1]),dim=-1).indices
        mask=torch.zeros_like(dense,dtype=torch.bool).scatter_(-1,inds,True)
        sparse=dense*mask; sparse=sparse/(sparse.sum(-1,keepdim=True)+1e-12)
        zd=dense@v; zs=sparse@v
        d=(zd-zs).abs().mean(dim=2).mean(dim=1,keepdim=True).reshape(dense.shape[0],1,h,w)
        return sparse,zs,d

    def _control(self,d):
        if self.mode=='zero': return torch.zeros_like(d)
        if self.mode=='const': return d.mean(dim=(-2,-1),keepdim=True).expand_as(d)
        if self.mode=='shuffle':
            b,c,h,w=d.shape; hh=(h//8)*8; ww=(w//8)*8
            z=d[:,:,:hh,:ww].reshape(b,c,hh//8,8,ww//8,8).transpose(2,4)
            # Fixed cyclic block permutation preserves all values, mean, and variance.
            z=torch.roll(z,shifts=(1,1),dims=(2,3))
            out=d.clone(); out[:,:,:hh,:ww]=z.transpose(2,4).reshape(b,c,hh,ww)
            return out
        if self.mode=='shift': return torch.roll(d,shifts=(1,1),dims=(-2,-1))
        return d

    def forward(self,x):
        b,c,h,w=x.shape
        qkv=self.qkv_dwconv(self.qkv(x)); q,k,v=[rearrange(t,'b (head c) h w -> b head c (h w)',head=self.num_heads) for t in qkv.chunk(3,dim=1)]
        q=F.normalize(q,dim=-1); k=F.normalize(k,dim=-1)
        logits=(q @ k.transpose(-2,-1).contiguous())*self.temperature
        dense=logits.softmax(dim=-1)
        sparse,zs,d=self._disagreement(dense,v,h,w)
        d=self._control(d)
        d=(d-d.mean(dim=(-2,-1),keepdim=True))/(d.abs().mean(dim=(-2,-1),keepdim=True)+self.epsilon)
        gate=torch.softmax(self.router(x+d),dim=1)
        if self.route_override=='constant': gate=torch.full_like(gate,0.5)
        self.last_gate=gate.detach()
        sparse_map=rearrange(zs,'b head c (h w) -> b (head c) h w',head=self.num_heads,h=h,w=w).mean(dim=1,keepdim=True)
        # Mean across heads is channel preserving after concatenation below.
        sparse_map=rearrange(zs,'b head c (h w) -> b (head c) h w',head=self.num_heads,h=h,w=w)
        sparse_feat=self.sparse_proj(sparse_map)
        comp_feat=self.comp3(x)+self.comp5(x)
        mixed=gate[:,0:1]*sparse_feat + gate[:,1:2]*comp_feat
        if self.disable_sparse: mixed=gate[:,1:2]*comp_feat
        update=self.output_proj(mixed)
        if self.disable_component: update=torch.zeros_like(update)
        a1=self.relu(logits)**2; a1=F.gelu(a1)*a1
        x_att=self.att_ca(rearrange(a1,'b head L c -> b c head L'))
        x_att=rearrange(x_att,'b c head L -> b head L c'); scale,shift=x_att.chunk(2,dim=-1)
        attn=dense*(1+scale)+shift
        out=attn@v; out=rearrange(out,'b head c (h w) -> b (head c) h w',head=self.num_heads,h=h,w=w)
        return self.project_out(out)+update

def make_model(checkpoint, mode='d', disable_sparse=False):
    model=build_model(seed=20261117)
    load_checkpoint(model,checkpoint)
    old=model.decoder_level2[0].attn
    model.decoder_level2[0].attn=DRDAttention(old,mode=mode,disable_sparse=disable_sparse)
    return model

def freeze_backbone(model):
    for p in model.parameters(): p.requires_grad=False
    for name,p in model.decoder_level2[0].attn.named_parameters():
        if name.startswith(('router.','comp3.','comp5.','sparse_proj.','output_proj.')): p.requires_grad=True
    return model

def new_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]
