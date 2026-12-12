import copy, math, json
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from common import build_model, pad_input

LEVELS=[('decoder_level3',6,192,8),('decoder_level2',4,96,4),('decoder_level1',2,96,2),('refinement',2,96,2)]

def _window(x, shift=0):
    B,C,H,W=x.shape
    ph=(8-H%8)%8; pw=(8-W%8)%8
    valid=torch.ones((B,1,H,W),device=x.device,dtype=torch.bool)
    if ph or pw:
        x=F.pad(x,(0,pw,0,ph),mode='reflect' if ph<H and pw<W else 'replicate')
        valid=F.pad(valid,(0,pw,0,ph),value=False)
    Hp,Wp=x.shape[-2:]
    if shift:
        x=torch.roll(x,(-shift,-shift),(-2,-1)); valid=torch.roll(valid,(-shift,-shift),(-2,-1))
        # A cyclic roll is only a layout operation.  Tokens that crossed the
        # image boundary are invalid keys for shifted-window attention.
        valid[..., -shift:, :] = False
        valid[..., :, -shift:] = False
    nw=(Hp//8)*(Wp//8)
    xt=x.reshape(B,C,Hp//8,8,Wp//8,8).permute(0,2,4,3,5,1).reshape(B,nw,64,C)
    vt=valid.reshape(B,1,Hp//8,8,Wp//8,8).permute(0,2,4,3,5,1).reshape(B,nw,64)
    return xt,vt,(H,W,Hp,Wp,shift)

def _unwindow(t,meta):
    H,W,Hp,Wp,shift=meta; B,n,T,C=t.shape
    x=t.reshape(B,Hp//8,Wp//8,8,8,C).permute(0,5,1,3,2,4).reshape(B,C,Hp,Wp)
    if shift:x=torch.roll(x,(shift,shift),(-2,-1))
    return x[...,:H,:W]

class CleanlinessGate(nn.Module):
    def __init__(self,c):
        super().__init__(); self.dw=nn.Conv2d(c,c,3,padding=1,groups=c,bias=True); self.pw1=nn.Conv2d(c,max(1,c//4),1); self.pw2=nn.Conv2d(max(1,c//4),1,1)
        nn.init.zeros_(self.pw2.weight); nn.init.zeros_(self.pw2.bias)
    def forward(self,u): return torch.sigmoid(self.pw2(F.gelu(self.pw1(self.dw(u)))))

class D3Attention(nn.Module):
    def __init__(self, old, channel_mode='orig', spatial_mode='none', gate=False):
        super().__init__(); self.num_heads=old.num_heads; self.channel_mode=channel_mode; self.spatial_mode=spatial_mode; self.use_gate=gate
        self.temperature=nn.Parameter(old.temperature.detach().clone()); self.qkv=copy.deepcopy(old.qkv); self.qkv_dwconv=copy.deepcopy(old.qkv_dwconv); self.project_out=copy.deepcopy(old.project_out); self.att_ca=copy.deepcopy(old.att_ca); self.relu=nn.ReLU()
        c=old.qkv.in_channels; self.dim=c; self.clean_gate=CleanlinessGate(c) if gate else None
        if spatial_mode!='none':
            cs=c//2; hs=old.num_heads; self.cs=cs; self.hs=hs
            self.proj_in_s=nn.Conv2d(c,3*cs,1,bias=False); self.dw_s=nn.Conv2d(3*cs,3*cs,3,padding=1,groups=3*cs,bias=False); self.proj_out_s=nn.Conv2d(cs,c,1,bias=False)
            nn.init.zeros_(self.proj_out_s.weight)
            self.log_tau=nn.Parameter(torch.full((hs,),math.log(10.0)))
            self.rel_bias=nn.Parameter(torch.zeros(225,hs)); nn.init.trunc_normal_(self.rel_bias,std=.02)
            self.fusion_dw=nn.Conv2d(c,c,3,padding=1,groups=c,bias=True); self.fuse1=nn.Conv2d(c+1,c//4,1); self.fuse2=nn.Conv2d(c//4,c,1)
            nn.init.zeros_(self.fuse2.weight); nn.init.zeros_(self.fuse2.bias)
            if spatial_mode=='dm': self.raw_gamma=nn.Parameter(torch.full((hs,),math.log(math.exp(2)-1)))
            else: self.raw_gamma=None
        else:self.cs=self.hs=None;self.raw_gamma=None
    def _channel(self,x,w=None):
        b,c,h,ww=x.shape; qkv=self.qkv_dwconv(self.qkv(x)); q,k,v=qkv.chunk(3,1)
        q=rearrange(q,'b (head c) h w -> b head c (h w)',head=self.num_heads); k=rearrange(k,'b (head c) h w -> b head c (h w)',head=self.num_heads); v=rearrange(v,'b (head c) h w -> b head c (h w)',head=self.num_heads)
        if w is not None:
            m=torch.sqrt(.10+.90*w); m=rearrange(m,'b 1 h w -> b 1 1 (h w)'); q=q*m;k=k*m
        q=F.normalize(q,dim=-1); k=F.normalize(k,dim=-1); attn=(q@k.transpose(-2,-1))*self.temperature
        a0=attn.softmax(-1); a1=F.gelu(self.relu(attn)**2)*(self.relu(attn)**2); a1=rearrange(a1,'b head L c -> b c head L'); xa=self.att_ca(a1); xa=rearrange(xa,'b c head L -> b head L c'); scale,shift=xa.chunk(2,-1); out=(attn.softmax(-1)*(1+scale)+shift)@v
        out = rearrange(out,'b head c (h w)->b (head c) h w',head=self.num_heads,h=h,w=ww)
        return self.project_out(out)
    def _spatial(self,u,w):
        B,C,H,W=u.shape; shift=0 if getattr(self,'block_index',0)%2==0 else 4
        qkv=self.dw_s(self.proj_in_s(u)).chunk(3,1); q,k,v=qkv
        qw,valid,meta=_window(q,shift); kw,validk,_=_window(k,shift); vw,_,_=_window(v,shift)
        q=rearrange(qw,'b n t (head c)->b n head t c',head=self.hs); k=rearrange(kw,'b n t (head c)->b n head t c',head=self.hs); v=rearrange(vw,'b n t (head c)->b n head t c',head=self.hs)
        q=F.normalize(q,dim=-1);k=F.normalize(k,dim=-1); score=torch.einsum('bnhqc,bnhkc->bnhqk',q,k)*self.log_tau.clamp(max=math.log(100)).exp().view(1,1,self.hs,1,1)
        # relative bias indices are computed in the fixed 8x8 window.
        yy,xx=torch.meshgrid(torch.arange(8,device=u.device),torch.arange(8,device=u.device),indexing='ij'); pos=(yy*8+xx).flatten(); rel=(pos[:,None]-pos[None,:])+112; rb=self.rel_bias[rel].permute(2,0,1); score=score+rb.view(1,1,self.hs,64,64)
        keymask=validk[:, :, None, None, :].expand(B,validk.shape[1],self.hs,64,64); qrymask=valid[:, :, None, :, None]
        if self.raw_gamma is not None:
            ww,_m,_=_window(w,shift); wk=ww[...,0]; score=score-F.softplus(self.raw_gamma).view(1,1,self.hs,1,1)*(1-wk[:, :, None,None,:])
        score=score.masked_fill(~keymask,float('-inf'))
        keep=min(16,64); idx=score.topk(keep,dim=-1).indices
        illegal=((~keymask.gather(-1,idx)) & qrymask).sum(); self.last_illegal=int(illegal.item())
        sel=torch.gather(v.unsqueeze(3).expand(B,v.shape[1],self.hs,64,64,v.shape[-1]),4,idx.unsqueeze(-1).expand(B,v.shape[1],self.hs,64,keep,v.shape[-1])); ss=torch.gather(score,4,idx); a=torch.softmax(ss.float(),-1).to(ss.dtype); a=torch.nan_to_num(a, nan=0.0); a=a*qrymask.to(a.dtype); out=(a.unsqueeze(-1)*sel).sum(-2); out=out.reshape(B,-1,64,self.cs); om=_unwindow(out,meta); return self.proj_out_s(om), {'valid':valid,'idx':idx,'scores':ss,'out':om}
    def forward(self,x):
        u=x; w=self.clean_gate(u) if self.clean_gate is not None else None
        oc=self._channel(u,w if self.channel_mode=='cc' else None); aux={}
        if self.spatial_mode!='none':
            spatial_w = w if w is not None else torch.zeros((u.shape[0],1,u.shape[2],u.shape[3]),device=u.device)
            os, aux = self._spatial(u, spatial_w)
            cond = (1-w) if w is not None else torch.zeros_like(u[:,:1])
            g = torch.sigmoid(self.fuse2(F.gelu(self.fuse1(torch.cat([self.fusion_dw(u),cond],1)))))
            out = oc + g*os
            aux.update({'w':w,'gate':g,'spatial':os})
        else:out=oc; aux.update({'w':w})
        self.last_aux=aux; return out

class D3Block(nn.Module):
    def __init__(self,old,channel_mode,spatial_mode,gate,index):
        super().__init__(); self.isAtt=old.isAtt; self.norm1=copy.deepcopy(old.norm1); self.attn=D3Attention(old.attn,channel_mode,spatial_mode,gate); self.attn.block_index=index; self.norm2=copy.deepcopy(old.norm2); self.ffn=copy.deepcopy(old.ffn)
    def forward(self,x):
        if self.isAtt:
            x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

class D3Model(nn.Module):
    def __init__(self,kind='M0',seed=100,shared_extra=None):
        super().__init__(); torch.manual_seed(seed); self.kind=kind; self.base=build_model(seed).train(); self.clean_layers=[]
        if kind in ('M_L1','M0'):
            self.net=self.base; return
        cm='cc' if kind in ('M1','M3') else 'orig'; sm='none' if kind=='M1' else ('wssa' if kind=='M2' else 'dm'); gate=kind in ('M1','M3')
        for path,n,c,h in LEVELS:
            seq=getattr(self.base,path)
            for i in range(n):
                old=seq[i]; new=D3Block(old,cm,sm,gate,i); seq[i]=new
                if shared_extra is not None and kind=='M3':
                    # caller may overwrite shared branch state after construction
                    pass
                if gate:self.clean_layers.append(new.attn)
        self.net=self.base
    def forward(self,inp_img,return_aux=False,clean_target=None):
        orig=inp_img.shape[-2:]
        xp,_=pad_input(inp_img)
        y=self.net(xp)[...,:orig[0],:orig[1]]
        aux=[]
        for a in self.clean_layers:
            if getattr(a,'last_aux',None) is not None: aux.append(a.last_aux)
        return (y,aux) if return_aux else y

def make_models(seed=100):
    """Build all conditions from one shared random base state."""
    models = {k:D3Model(k,seed) for k in ('M_L1','M0','M1','M2','M3')}
    base_state = models['M0'].base.state_dict()
    for model in models.values():
        model.base.load_state_dict({k: v for k, v in base_state.items() if k in model.base.state_dict()}, strict=False)

    # Matching auxiliary modules are paired across conditions.  This keeps
    # the only intended initialization difference in M3's extra gamma.
    m1_attn = [m for m in models['M1'].modules() if isinstance(m, D3Attention)]
    m3_attn = [m for m in models['M3'].modules() if isinstance(m, D3Attention)]
    m2_attn = [m for m in models['M2'].modules() if isinstance(m, D3Attention)]
    for a, b in zip(m1_attn, m3_attn):
        if a.clean_gate is not None:
            b.clean_gate.load_state_dict(a.clean_gate.state_dict(), strict=True)
    for a, b in zip(m2_attn, m3_attn):
        for name in ('proj_in_s', 'dw_s', 'proj_out_s', 'fusion_dw', 'fuse1', 'fuse2'):
            getattr(b, name).load_state_dict(getattr(a, name).state_dict(), strict=True)
        b.log_tau.data.copy_(a.log_tau.data)
        b.rel_bias.data.copy_(a.rel_bias.data)
    return models
