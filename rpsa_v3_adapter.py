"""RPSA v3 spatial adapter, with explicit spatial/head axes and fixed scores."""
import hashlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import build_model, load_checkpoint
from rpsa_model import PriorPredictor, prior_maps
from rpsa_v3_common import (CHECKPOINT, OLD, RUN, SEED, StructurePredictor,
                            config, sobel, select)


def windows(x, heads=4):
    b,c,h,w=x.shape
    ph,pw=(-h)%8,(-w)%8
    x=F.pad(x,(0,pw,0,ph),mode='reflect' if ph<h and pw<w else 'replicate')
    hp,wp=x.shape[-2:]
    return x.reshape(b,heads,c//heads,hp//8,8,wp//8,8).permute(0,3,5,1,4,6,2).reshape(b,-1,heads,64,c//heads)


def unwindow(z,h,w):
    b,_,heads,_,dim=z.shape
    nh,nw=(h+7)//8,(w+7)//8
    # z[B,N,H,Q,C] -> [B,N,H,C,Q], then channel=H*C.
    return z.reshape(b,nh,nw,heads,8,8,dim).permute(0,3,6,1,4,2,5).reshape(b,heads*dim,nh*8,nw*8)[...,:h,:w]


def shuffle8(x,seed=SEED):
    b,c,h,w=x.shape;ph,pw=(-h)%8,(-w)%8
    z=F.pad(x,(0,pw,0,ph),mode='reflect' if ph<h and pw<w else 'replicate')
    hp,wp=z.shape[-2:];nh,nw=hp//8,wp//8
    blocks=z.reshape(b,c,nh,8,nw,8).permute(0,1,2,4,3,5).reshape(b,c,-1,8,8)
    gen=torch.Generator(device=x.device).manual_seed(seed)
    perm=torch.randperm(nh*nw,generator=gen,device=x.device)
    return blocks[:,:,perm].reshape(b,c,nh,nw,8,8).permute(0,1,2,4,3,5).reshape(b,c,hp,wp)[...,:h,:w]


def aggregate(scores,values,indices=None):
    if indices is None:
        return torch.softmax(scores,-1)@values
    weights=torch.softmax(torch.gather(scores,-1,indices),-1)
    dense_weights=torch.zeros_like(scores).scatter(-1,indices,weights)
    return dense_weights@values


def module_hash(items):
    h=hashlib.sha256()
    for name,value in items:
        h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class SpatialAdapter(nn.Module):
    def __init__(self,old,thresholds,tau_s,treatment='T2'):
        super().__init__()
        self.base=old;self.thresholds=thresholds;self.tau_s=tau_s;self.treatment=treatment
        self.rain=PriorPredictor(96)
        self.structure=StructurePredictor()
        self.delta=nn.Conv2d(288,96,1,bias=False)
        nn.init.zeros_(self.delta.weight)
        self.r_head=nn.Conv2d(96,3,1)
        self.u_head=nn.Conv2d(96,1,1)
        self.mode='normal';self.current=None;self.oracle=None
        self.outputs={};self.stats={};self.collect=False

    def forward(self,x):
        original=self.base(x)
        b,c,h,w=x.shape
        q,k,v=[windows(z) for z in self.base.qkv_dwconv(self.base.qkv(x)).chunk(3,1)]
        sim=F.normalize(q,dim=-1)@F.normalize(k,dim=-1).transpose(-1,-2)
        rh,uh=self.rain(x,*self.current['phi'])
        sh=self.structure(x,self.current['edge'])
        r,s=rh,sh
        mode=self.mode
        if mode=='oracle':
            if self.training or self.oracle is None:
                raise ValueError('Oracle allowed only in eval with explicitly supplied dev targets')
            r=F.interpolate(self.oracle[0],size=(h,w),mode='area')
            s=F.interpolate(self.oracle[1],size=(h,w),mode='area')
        elif mode=='shuffle' or self.treatment=='T3':
            r,s=shuffle8(r),shuffle8(s,SEED+1000)
        elif mode=='constant':
            r=r.mean((-2,-1),keepdim=True).expand_as(r)
            s=s.mean((-2,-1),keepdim=True).expand_as(s)
        rp=windows(r,heads=1)[:,:,:, :,0].unsqueeze(-2)
        sp=windows(s,heads=1)[:,:,:, :,0].unsqueeze(-2)
        bg=sim+.25*sp-.50*rp
        rain=sim+.50*rp
        if self.treatment=='T1':
            ib=ir=None
        else:
            ib,ir=select(bg),select(rain)
        ob=unwindow(aggregate(bg,v,ib),h,w)
        orain=unwindow(aggregate(rain,v,ir),h,w)
        if mode=='no_bg' or self.treatment=='T4':
            ob=ob*0
        if mode=='no_rain' or self.treatment=='T5':
            orain=orain*0
        delta=self.delta(torch.cat([ob,orain,x],1))
        r2=self.r_head(orain)
        u2=torch.sigmoid(self.u_head(orain))
        self.outputs={'r2':r2,'u2':u2,'r_hat':rh,'u_hat':uh,'s_hat':sh,'bg':ob,'rain':orain,'delta':delta}
        if self.collect:
            self.stats={'bg_norm':float(ob.detach().square().mean().sqrt()),
                        'rain_norm':float(orain.detach().square().mean().sqrt()),
                        'delta_norm':float(delta.detach().square().mean().sqrt()),
                        'bg_indices':None if ib is None else ib.detach().cpu().to(torch.uint8),
                        'rain_indices':None if ir is None else ir.detach().cpu().to(torch.uint8)}
        return original+delta


class RPSAv3(nn.Module):
    def __init__(self,treatment='T2',seed=SEED,pretrained=True):
        super().__init__()
        import json
        torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        self.base=build_model(seed=None)
        load_checkpoint(self.base,CHECKPOINT)
        cfg=config()
        self.tau_s=float(json.loads((RUN/'V2/thresholds.json').read_text())['tau_s'])
        self.base.decoder_level2[0].attn=SpatialAdapter(self.base.decoder_level2[0].attn,cfg['thresholds'],self.tau_s,treatment)
        if pretrained:
            self.adapter.rain.load_state_dict(torch.load(OLD/'predictor.pth',map_location='cpu',weights_only=False)['params'])
            self.adapter.structure.load_state_dict(torch.load(RUN/'V2/structure_predictor.pth',map_location='cpu',weights_only=False)['params'])
        self.freeze_backbone()

    @property
    def adapter(self):
        return self.base.decoder_level2[0].attn

    def freeze_backbone(self):
        self.requires_grad_(False)
        for n,p in self.adapter.named_parameters():
            if not n.startswith('base.'):
                p.requires_grad_(True)

    def new_items(self):
        return [(n,p) for n,p in self.adapter.state_dict().items() if not n.startswith('base.')]

    def backbone_items(self):
        prefix='decoder_level2.0.attn.'
        for n,p in self.base.state_dict().items():
            if n.startswith(prefix) and not n.startswith(prefix+'base.'):
                continue
            yield n.replace(prefix+'base.',prefix),p

    def forward(self,x):
        self.adapter.current={'phi':prior_maps(x,self.adapter.thresholds),'edge':sobel(x)}
        return self.base(x)
