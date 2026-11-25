"""Query-write intervention and bounded independent gates; old selector is unchanged."""
import torch
from torch import nn
import torch.nn.functional as F
from rpsa_v3_adapter import RPSAv3, SpatialAdapter, windows, unwindow, aggregate, shuffle8
from rpsa_v3_common import SEED, select


class QueryHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.first=nn.Conv2d(98,16,1)
        self.last=nn.Conv2d(16,3,1)
        nn.init.zeros_(self.last.weight);nn.init.zeros_(self.last.bias)

    def forward(self,x,r,s):
        return 1+.5*torch.tanh(self.last(F.gelu(self.first(torch.cat([x.detach(),r.detach(),s.detach()],1)))))


def cycle_loss(yhat,r2,x,cut=False):
    py=F.interpolate(yhat,size=r2.shape[-2:],mode='area')
    px=F.interpolate(x,size=r2.shape[-2:],mode='area')
    return F.l1_loss((py.detach() if cut else py)+r2,px)


class QueryAdapter(SpatialAdapter):
    def enable_query(self,condition,seed,legacy):
        # Do not consume the common-module or training RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed+1000003)
            self.query=QueryHead()
        self.condition=condition;self.legacy=legacy
        self.write_mode='normal';self.gt_masks=None;self.read_cache=None;self.reuse_reads=False
        self.key_invariance_checks=0

    def forward(self,x):
        b,c,h,w=x.shape
        if self.reuse_reads:
            if self.training or self.read_cache is None:raise ValueError('Cached writes are eval-only')
            cache=self.read_cache
            if not torch.equal(x,cache['x']):raise ValueError('Query input changed under fixed-read intervention')
            original,rh,uh,sh,ob,orr,ib,ir=tuple(cache[k] for k in ['original','rh','uh','sh','ob','orr','ib','ir'])
            self.key_invariance_checks+=1
        else:
            original=self.base(x)
            q,k,v=[windows(z) for z in self.base.qkv_dwconv(self.base.qkv(x)).chunk(3,1)]
            sim=F.normalize(q,dim=-1)@F.normalize(k,dim=-1).transpose(-1,-2)
            rh,uh=self.rain(x,*self.current['phi']);sh=self.structure(x,self.current['edge'])
            r,s=rh,sh
            if self.mode=='oracle':
                if self.training or self.oracle is None:raise ValueError('Explicit dev-only eval Oracle required')
                r=F.interpolate(self.oracle[0],size=(h,w),mode='area');s=F.interpolate(self.oracle[1],size=(h,w),mode='area')
            elif self.mode=='shuffle' or self.treatment=='T3':r,s=shuffle8(r),shuffle8(s,SEED+1000)
            elif self.mode=='constant':r=r.mean((-2,-1),keepdim=True).expand_as(r);s=s.mean((-2,-1),keepdim=True).expand_as(s)
            rp=windows(r,1).squeeze(-1).unsqueeze(-2);sp=windows(s,1).squeeze(-1).unsqueeze(-2)
            bg=sim+.25*sp-.50*rp;rain=sim+.50*rp
            ib,ir=(None,None) if self.treatment=='T1' else (select(bg),select(rain))
            ob=unwindow(aggregate(bg,v,ib),h,w);orr=unwindow(aggregate(rain,v,ir),h,w)
            if self.legacy:
                # Exact old T4/T5 auxiliary-head semantics; A1 must audit saved models.
                if self.treatment=='T4' or self.mode=='no_bg':ob=ob*0
                if self.treatment=='T5' or self.mode=='no_rain':orr=orr*0
            if self.collect:
                self.stats={}
                for name,score,idx in [('bg',bg,ib),('rain',rain,ir)]:
                    weights=(score if idx is None else score.gather(-1,idx)).softmax(-1)
                    self.stats[name+'_entropy']=float((-(weights*weights.clamp_min(1e-30).log()).sum(-1)/torch.log(weights.new_tensor(weights.shape[-1]))).mean().detach())
                aa=ob.detach().flatten();bb=orr.detach().flatten()
                self.stats['branch_cosine']=float(F.cosine_similarity(aa[None],bb[None]))
                self.stats['branch_centered_cosine']=float(F.cosine_similarity((aa-aa.mean())[None],(bb-bb.mean())[None]))
            if not self.training:
                self.read_cache=dict(zip(['x','original','rh','uh','sh','ob','orr','ib','ir'],[x,original,rh,uh,sh,ob,orr,ib,ir]))
        pieces=[F.conv2d(z,self.delta.weight[:,i*96:(i+1)*96]) for i,z in enumerate([ob,orr,x])]
        rr,ss=rh,sh
        if self.write_mode=='shift_prior_inputs':
            shift=(h//2,w//2);rr=torch.roll(rr,shift,(-2,-1));ss=torch.roll(ss,shift,(-2,-1))
        if self.condition in ('C00','C10') or self.legacy:g=x.new_ones((b,3,h,w))
        else:g=self.query(x,rr,ss)
        raw_gate=g
        if self.condition=='CM1' or self.write_mode=='mean':g=g.mean((-2,-1),keepdim=True).expand_as(g)
        if self.write_mode=='shift_g':g=torch.roll(g,(h//2,w//2),(-2,-1))
        if self.write_mode=='ones':g=torch.ones_like(g)
        if self.write_mode=='all_off':g=torch.zeros_like(g)
        if self.write_mode=='rms':
            coeff=[]
            for j,d in enumerate(pieces):
                energy=d.square().mean((1,2,3),keepdim=True)
                v=((g[:,j:j+1]*d).square().mean((1,2,3),keepdim=True)/(energy+1e-12)).sqrt()
                coeff.append(torch.where(energy==0,torch.ones_like(v),v))
            g=torch.cat(coeff,1).expand_as(g)
        if self.write_mode in ('no_bg','no_rain','no_x','only_x'):
            g=g.clone()
            for j,name in enumerate(['no_bg','no_rain','no_x']):
                if self.write_mode==name or (self.write_mode=='only_x' and j<2):g[:,j]=0
        if self.write_mode.startswith('gt_off_'):
            if self.training or self.gt_masks is None:raise ValueError('GT query masks are diagnostic eval only')
            _,_,branch,quad=self.write_mode.split('_',3)
            g=g.clone();j={'bg':0,'rain':1}[branch]
            g[:,j:j+1]=g[:,j:j+1]*~self.gt_masks[quad]
        # Preserve the original concat convolution bit for bit when no query modulation.
        if (self.legacy and self.write_mode=='normal') or (self.condition in ('C00','C10') and self.write_mode=='normal'):
            delta=self.delta(torch.cat([ob,orr,x],1))
        else:delta=sum(g[:,j:j+1]*d for j,d in enumerate(pieces))
        r2=self.r_head(orr);u2=torch.sigmoid(self.u_head(orr))
        self.outputs={'r2':r2,'u2':u2,'r_hat':rh,'u_hat':uh,'s_hat':sh,'bg':ob,'rain':orr,'delta':delta,
                      'g':g,'raw_g':raw_gate,'pieces':pieces,'x':x,'bg_indices':ib,'rain_indices':ir}
        return original+delta


def make_model(condition='C11',seed=20261124,old_condition=None,state=None):
    treatment=old_condition or ('T1' if condition=='CD1' else 'T2')
    model=RPSAv3(treatment,seed=seed)
    if old_condition is not None:
        model.load_state_dict(state,strict=True) # Strict old load before adding new head.
    model.adapter.__class__=QueryAdapter
    model.adapter.enable_query(condition,seed,old_condition is not None)
    if condition in ('C00','C10') or old_condition is not None:model.adapter.query.requires_grad_(False)
    return model
