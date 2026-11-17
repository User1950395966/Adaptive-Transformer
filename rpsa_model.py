"""RPSA v2 rain-prior spatial sparse adapter."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from common import build_model, load_checkpoint

LAYER='decoder_level2.0.attn'

def prior_maps(image, thresholds):
    """Return phi_hp, phi_cc in [0,1] from padded RGB BCHW input."""
    hp=image-F.avg_pool2d(image,3,1,1)
    phi_hp=hp.abs().mean(1,keepdim=True)
    phi_cc=hp.std(1,unbiased=False,keepdim=True)/(hp.abs().mean(1,keepdim=True)+1e-6)
    thp=torch.as_tensor(thresholds['phi_hp'],device=image.device); thc=torch.as_tensor(thresholds['phi_cc'],device=image.device)
    return (phi_hp/thp.clamp_min(1e-6)).clamp(0,1),(phi_cc/thc.clamp_min(1e-6)).clamp(0,1)

def pad_feature(x):
    h,w=x.shape[-2:]; ph=(-h)%8; pw=(-w)%8
    mode='reflect' if ph<h and pw<w else 'replicate'
    return F.pad(x,(0,pw,0,ph),mode=mode),(h,w,ph,pw,mode)

def window_tokens(x):
    # BCHW -> B, windows, channels, 64
    b,c,h,w=x.shape
    return x.reshape(b,c,h//8,8,w//8,8).permute(0,2,4,1,3,5).reshape(b,(h//8)*(w//8),c,64)

def merge_tokens(x,h,w):
    # B, windows, C, 64 -> BCHW
    b,n,c,_=x.shape; nh=h//8; nw=w//8
    return x.reshape(b,nh,nw,c,8,8).permute(0,3,1,4,2,5).reshape(b,c,h,w)

class PriorPredictor(nn.Module):
    def __init__(self, dim=96):
        super().__init__(); self.proj=nn.Conv2d(dim+2,2,1)
    def forward(self, feat, phi_hp, phi_cc):
        p=F.interpolate(torch.cat([phi_hp,phi_cc],1),size=feat.shape[-2:],mode='area')
        z=self.proj(torch.cat([feat,p],1)); return torch.sigmoid(z[:,0:1]),torch.sigmoid(z[:,1:2])

class RPSAAttention(nn.Module):
    def __init__(self, old, thresholds, mode='rpsa', window=8, k=24, anchor=4):
        super().__init__(); self.base=old; self.mode=mode; self.window=window; self.k=k; self.anchor=anchor
        dim=old.qkv.in_channels; self.dim=dim; self.thresholds={k:torch.as_tensor(v).float() for k,v in thresholds.items()}
        self.predictor=PriorPredictor(dim)
        self.delta=nn.Conv2d(dim*3,dim,1,bias=False); nn.init.zeros_(self.delta.weight)
        self.r_head=nn.Conv2d(dim,3,1); self.u_head=nn.Conv2d(dim,1,1)
        self.prior_mode='normal'; self.ablation='normal'; self.collect_stats=False; self.last_stats={}; self.last_pred=None

    def _select(self, score):
        # score B,N,H,Q,K. Corners are fixed, remaining 20 are top score.
        b,n,h,q,k=score.shape; corners=torch.tensor([0,7,56,63],device=score.device)
        corner_mask=torch.zeros(k,dtype=torch.bool,device=score.device); corner_mask[corners]=True
        rem=score.masked_fill(corner_mask.view(1,1,1,1,k),float('-inf'))
        extra=rem.topk(self.k-self.anchor,dim=-1).indices
        fixed=corners.view(1,1,1,1,self.anchor).expand(b,n,h,q,self.anchor)
        return torch.cat([fixed,extra],-1)

    def _gather(self,x,indices):
        # x B,N,H,K,C; indices B,N,H,Q,Kkeep
        return torch.gather(x.unsqueeze(3).expand(*x.shape[:3],indices.shape[3],x.shape[-2],x.shape[-1]),4,indices.unsqueeze(-1).expand(*indices.shape,x.shape[-1]))

    def forward(self,x):
        b,c,h,w=x.shape
        # Exact original AST-v2 path is retained as an untouched submodule.
        fast=self.base(x)
        qkv=self.base.qkv_dwconv(self.base.qkv(x)); q,k,v=[rearrange(t,'b (head c) h w -> b head c (h w)',head=self.base.num_heads) for t in qkv.chunk(3,1)]
        q=F.normalize(q,dim=-1); k=F.normalize(k,dim=-1)
        xpad,shape=pad_feature(x); h0,w0,ph,pw,_=shape; hp,wp=h0+ph,w0+pw
        # Build padded q/k/v maps in feature space before window partitioning.
        qflat,kflat,vflat=[rearrange(t,'b (head c) h w -> b head c (h w)',head=self.base.num_heads) for t in qkv.chunk(3,1)]
        qmap,kmap,vmap=[rearrange(t,'b head c (h w)->b (head c) h w',head=self.base.num_heads,h=h,w=w) for t in (qflat,kflat,vflat)]
        qwin, _=pad_feature(qmap); kwin,_=pad_feature(kmap); vwin,_=pad_feature(vmap)
        qwin=window_tokens(qwin).reshape(b,-1,self.base.num_heads,64,self.dim//self.base.num_heads)
        kwin=window_tokens(kwin).reshape(b,-1,self.base.num_heads,64,self.dim//self.base.num_heads)
        vwin=window_tokens(vwin).reshape(b,-1,self.base.num_heads,64,self.dim//self.base.num_heads)
        phi_hp,phi_cc=getattr(self,'current_prior',(None,None))
        if phi_hp is None: raise RuntimeError('RPSA prior not set')
        pp=F.interpolate(torch.cat([phi_hp,phi_cc],1),size=(h,w),mode='area'); pp,_=pad_feature(pp); pwin=window_tokens(pp).permute(0,1,3,2).reshape(b,-1,2,64)
        pred_r,pred_u=self.predictor(x,phi_hp,phi_cc)
        if self.prior_mode=='shuffle':
            pred_r=torch.roll(pred_r,shifts=(1,1),dims=(-2,-1)); pred_u=torch.roll(pred_u,shifts=(1,1),dims=(-2,-1))
        elif self.prior_mode=='constant':
            pred_r=pred_r.mean(dim=(-2,-1),keepdim=True).expand_as(pred_r); pred_u=pred_u.mean(dim=(-2,-1),keepdim=True).expand_as(pred_u)
        pr,_=pad_feature(pred_r); pu,_=pad_feature(pred_u); rwin=window_tokens(pr).permute(0,1,3,2).reshape(b,-1,1,64); uwin=window_tokens(pu).permute(0,1,3,2).reshape(b,-1,1,64)
        sim=torch.einsum('bnhqc,bnhkc->bnhqk',qwin,kwin)
        bg=sim-0.50*rwin.unsqueeze(2)-0.25*uwin.unsqueeze(2); rain=sim+0.50*rwin.unsqueeze(2)+0.25*uwin.unsqueeze(2)
        if self.mode=='dense':
            ib=ir=torch.arange(64,device=x.device).view(1,1,1,1,64).expand(b,sim.shape[1],self.base.num_heads,64,64)
        else: ib=self._select(bg); ir=self._select(rain)
        def aggregate(scores,inds):
            kk=kwin.unsqueeze(3).expand(b,kwin.shape[1],kwin.shape[2],64,64,kwin.shape[-1]); vv=vwin.unsqueeze(3).expand_as(kk)
            ksel=torch.gather(kk,4,inds.unsqueeze(-1).expand(*inds.shape,kwin.shape[-1])); vsel=torch.gather(vv,4,inds.unsqueeze(-1).expand(*inds.shape,vwin.shape[-1]))
            qscore=torch.gather(scores,4,inds); a=torch.softmax(qscore,-1); return torch.sum(a.unsqueeze(-1)*vsel,-2)
        ob=aggregate(bg,ib); orain=aggregate(rain,ir)
        if self.ablation=='no_rain': orain=torch.zeros_like(orain)
        if self.ablation=='no_bg': ob=torch.zeros_like(ob)
        obmap=merge_tokens(ob.reshape(b,-1,self.dim,64),hp,wp); ormap=merge_tokens(orain.reshape(b,-1,self.dim,64),hp,wp)
        fmap=xpad
        delta=self.delta(torch.cat([obmap,ormap,fmap],1))
        r2=torch.sigmoid(self.r_head(ormap[...,:h,:w])); u2=torch.sigmoid(self.u_head(ormap[...,:h,:w]))
        self.last_pred=(pred_r,pred_u); self.last_pred2=(r2,u2); self.last_stats={'bg_indices':ib.detach(),'rain_indices':ir.detach(),'output_delta':delta.detach()}
        if self.collect_stats:
            self.last_stats['bg_rain_overlap']=float((ib.unsqueeze(-1)==ir.unsqueeze(-2)).any(-1).float().mean().item())
            self.last_stats['bg_corner_overlap']=float((ib.unsqueeze(-1)==torch.tensor([0,7,56,63],device=x.device)).any(-1).float().mean().item())
        # RPSA residual is cropped back to feature shape before adding to AST output.
        delta=delta[...,:h,:w]
        return fast+delta

class RPSAModel(nn.Module):
    def __init__(self, base, thresholds, mode='rpsa'):
        super().__init__(); self.base=base; old=base.decoder_level2[0].attn; self.adapter=RPSAAttention(old,thresholds,mode=mode); base.decoder_level2[0].attn=self.adapter; self.adapter=base.decoder_level2[0].attn
    def forward(self,inp):
        phi=prior_maps(inp,self.adapter.thresholds); self.adapter.current_prior=phi; return self.base(inp)
    def adapter_module(self): return self.adapter

def make_rpsa(checkpoint, thresholds, mode='rpsa', seed=None):
    base=build_model(seed=seed); load_checkpoint(base,checkpoint); return RPSAModel(base,thresholds,mode=mode)

def state_hash(module):
    import hashlib
    h=hashlib.sha256()
    for k,v in module.state_dict().items(): h.update(k.encode()); h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
