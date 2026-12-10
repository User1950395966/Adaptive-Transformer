"""Stream full-resolution region and attention statistics. GT is only used by observers."""
from collections import defaultdict
import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from common import pad_input, write_json
from .data import REGIONS, RUN
from .model import Model, partition
from .train import read_checkpoint, to_hwc, csv_write
from metrics import evaluate

INTERVENTIONS=('mean','shuffle','no_cc','no_key','no_cond')


def targets(inp,gt,regions):
    r=(inp-gt).abs().mean(1,keepdim=True)
    k=gt.new_tensor([[-1,0,1],[-2,0,2],[-1,0,1]])[None,None]/8
    s=(F.conv2d(gt,k.expand(3,1,3,3),padding=1,groups=3).abs()+F.conv2d(gt,k.transpose(-1,-2).expand(3,1,3,3),padding=1,groups=3).abs()).mean(1,keepdim=True)
    rn=(r/regions['tau_r']).clamp(0,1)
    sn=(s/regions['tau_s']).clamp(0,1)
    return r,rn,sn


def decomposition(y,gt,r,s,threshold):
    rr,ss=r>threshold['t_R'],s>threshold['t_S']
    error=(y.double()-gt.double()).square().mean(1,keepdim=True)
    groups={}
    for name,mask in [('RH_SH',rr&ss),('RH_SL',rr&~ss),('RL_SH',~rr&ss),('RL_SL',~rr&~ss)]:
        n=int(mask.sum()); e=float(error[mask].sum())
        groups[name]=dict(area=n/error.numel(),conditional_mse=e/n if n else None,contribution=e/error.numel())
    residual=abs(sum(x['contribution'] for x in groups.values())-float(error.mean()))
    assert residual<1e-12
    return groups,residual


class Observer:
    def __init__(self, model, regions):
        self.model=model
        self.regions=regions
        self.layer=defaultdict(lambda:defaultdict(float))
        self.head=defaultdict(lambda:None)
        self.low=defaultdict(list)
        self.key_matrices={}

    def attach(self, raw):
        t, meta=pad_input(raw)
        valid=F.pad(torch.ones_like(raw),(0,meta['pad_right'],0,meta['pad_bottom']))
        hooks=[]
        for n,a in self.model.layers.items():
            def before(m,args,name=n):
                h,w=args[0].shape[-2:]
                v=F.interpolate(valid,size=(h,w),mode='area')==1
                c=1-(F.interpolate(t,size=(h,w),mode='area')/self.regions['tau_r']).clamp(0,1)
                # Full-grid and downsampled diagnostic thresholds are both previously frozen.
                threshold=self.regions['thresholds']['t_R'] if (h,w)==tuple(t.shape[-2:]) else self.regions['thresholds']['t_Rf']
                high=(1-c)>threshold
                d=self.layer[name]; d['positions']+=v.numel();d['valid']+=int(v.sum())
                if m.space:
                    vv=partition(v,m.shift)[...,0]
                    hh=partition(high,m.shift)[...,0]
                    m.audit=lambda _,legal,weights:self.keys(name,vv,hh,legal,weights)
                    def reduction(oc,os,g):
                        low=(v&~high).expand_as(os)
                        valid_c=v.expand_as(os)
                        d['channel_abs_sum']+=float(oc[valid_c].abs().sum())
                        d['space_abs_sum']+=float(os[valid_c].abs().sum())
                        d['gate_sum']+=float(g[valid_c].sum())
                        d['gate_square_sum']+=float(g[valid_c].square().sum())
                        d['branch_points']+=int(valid_c.sum())
                        hist=torch.bincount((20*g[valid_c]).long().clamp(0,19),minlength=20).cpu().numpy()
                        self.key_matrices[name]=self.key_matrices.get(name,np.zeros(20))+hist
                        self.low[name].append((float((g*os)[low].abs().sum()),int(low.sum())))
                    m.summary=reduction
                m._diag_valid=v;m._diag_target=c
            def after(m,args,out,name=n):
                v,c=m._diag_valid,m._diag_target
                if m.last_w is not None:
                    x=m.last_w[v].double();y=c[v].double();d=self.layer[name]
                    for k,z in [('x',x),('y',y),('xx',x.square()),('yy',y.square()),('xy',x*y),('abs',(x-y).abs())]:
                        d[k]+=float(z.sum())
                m.audit=None;m.summary=None
                del m._diag_valid,m._diag_target
            hooks.append(a.register_forward_pre_hook(before));hooks.append(a.register_forward_hook(after))
        return hooks

    def keys(self,name,valid,high,legal,weights):
        # Apply the same original-area filter to the candidate pool and selected keys.
        total=None
        for j in range(0, weights.shape[1], 32):
            sl=slice(j,j+32)
            w=weights[:,sl]
            l=legal[sl][None,:,None]
            q=valid[:,sl,None,:,None]
            key=valid[:,sl,None,None,:]
            polluted=high[:,sl,None,None,:]&key
            hq=q&high[:,sl,None,:,None]
            selected=(w>0)&key&q
            assert not ((w>0)&~l).any()
            entropy=-(w*w.clamp_min(1e-30).log()).masked_fill(~selected,0).sum(-1)
            er=(w*selected).sum(-1)
            eff=(entropy+er.clamp_min(1e-30).log()*er).div(er.clamp_min(1e-30)).exp().masked_fill(er==0,0)
            def agg(x): return x.expand(-1,-1,w.shape[2],-1,-1).sum((0,1,3,4),dtype=torch.float64)
            cols=[agg(l&key&hq),agg(l&polluted&hq),agg(selected&hq),agg(selected&polluted&hq),agg(w*selected*hq),agg(w*polluted*selected*hq),agg(selected),agg(q),agg(selected.diagonal(dim1=-1,dim2=-2)[...,None]),agg(entropy[...,None]*q),agg(eff[...,None]*q)]
            local=torch.stack(cols,1).cpu().numpy()
            total=local if total is None else total+local
        self.head[name]=total if self.head[name] is None else self.head[name]+total

    def report(self, low_errors):
        def div(x,y):return x/y if y else None
        out={}
        for n,x in self.layer.items():
            m=self.model.layers[n];num=x['valid']
            row=dict(valid_positions=int(num),excluded_fraction=1-num/x['positions'])
            if m.clean is not None:
                var=max(0,x['xx']/num-(x['x']/num)**2)
                target_var=max(0,x['yy']/num-(x['y']/num)**2)
                row.update(clean_MAE=x['abs']/num,clean_variance=var,clean_pearson=div(x['xy']/num-x['x']*x['y']/num**2,math.sqrt(var*target_var)))
            if m.space:
                vals=[]
                for ca,pc,sel,ps,weight,pw,total,q,own,ent,eff in self.head[n]:
                    vals.append(dict(high_query_pool_pollution=div(pc,ca),high_query_selected_pollution=div(ps,sel),high_query_attention_pollution=div(pw,weight),selected_keys=div(total,q),self_key_fraction=div(own,total),attention_entropy_on_original_area=div(ent,q),effective_keys=div(eff,q),illegal_keys=0))
                low=np.array([a/b if b else np.nan for a,b in self.low[n]])
                clean=np.isfinite(low)&np.isfinite(low_errors)
                corr=np.corrcoef(low[clean],np.array(low_errors)[clean])[0,1] if clean.sum()>1 and np.std(low[clean])>0 and np.std(np.array(low_errors)[clean])>0 else None
                row.update(heads=vals,tau=m.log_tau.detach().clamp(max=math.log(100)).exp().tolist(),gamma=F.softplus(m.raw_gamma).tolist() if m.raw_gamma is not None else None,
                           rel_bias_std=float(m.rel_bias.std()),channel_mean_abs=x['channel_abs_sum']/x['branch_points'],spatial_mean_abs=x['space_abs_sum']/x['branch_points'],
                           gate_mean=x['gate_sum']/x['branch_points'],gate_var=max(0,x['gate_square_sum']/x['branch_points']-(x['gate_sum']/x['branch_points'])**2),gate_histogram_20=self.key_matrices[n].tolist(),low_rain_spatial_and_error_corr=corr)
            out[n]=row
        return out


@torch.inference_mode()
def run(root,data,net):
    regions=json.loads(REGIONS.read_text())
    write_json(root/'diagnostic_protocol.json',dict(heads='all heads of all 14 modified blocks',shuffle_rule='roll both axes by half size, at least 1',thresholds=regions['thresholds']))
    per=[]; quadrants=[]; diagnostics={}
    for path in sorted((root/'tracks').glob('*/*/final.pth')):
        kind=path.parent.name;seed=int(path.parent.parent.name)
        state=read_checkpoint(path)
        m=Model(kind,seed).cuda().eval();m.load_state_dict(state['model']);del state
        obs=Observer(m,regions) if kind in ('M1','M2','M3') else None
        low_errors=[]
        for sid in data.dev:
            x=data.whole(sid,'input','diagnose');gt=data.whole(sid,'gt','diagnose')
            raw,r,s=targets(x,gt,regions)
            hooks=obs.attach(raw) if obs else []
            fields=dict(seed=seed,kind=kind,sample_id=sid,scene_id=data.allowed[sid]['scene_id'])
            for intervention in (None,*INTERVENTIONS) if kind=='M3' else (None,):
                for layer in m.layers.values(): layer.intervention=intervention
                out=m(x).clamp(0,1)
                assert torch.isfinite(out).all()
                if intervention is None:
                    for h in hooks:h.remove()
                reg,err=decomposition(out,gt,r,s,regions['thresholds'])
                if intervention is None:
                    low_errors.append(reg['RL_SH']['contribution']+reg['RL_SL']['contribution'])
                for name,val in reg.items():
                    quadrants.append(dict(**fields,intervention=intervention or 'none',region=name,reconstruction_error=err,**val))
                if intervention:
                    ms=evaluate(to_hwc(out),to_hwc(gt),'project_rgb_float')
                    per.append(dict(**fields,intervention=intervention,lpips=float(net(out,gt,normalize=True).mean()),**ms))
        if obs: diagnostics[f'{kind}/{seed}']=obs.report(low_errors)
        del m, obs; torch.cuda.empty_cache()
    lookup={(r['seed'],r['kind'],r['sample_id'],r['region'],r['intervention']):r['contribution'] for r in quadrants}
    refs={'M0':'M_L1','M1':'M0','M2':'M0','M3':'M0','M_aux':'M2','M3_noCC':'M3','M3_noKey':'M3','M3_noCond':'M3','M2_dense':'M2'}
    for r in quadrants:
        base=r['kind'] if r['intervention']!='none' else refs.get(r['kind'])
        prior=lookup.get((r['seed'],base,r['sample_id'],r['region'],'none'))
        r.update(baseline=base,contribution_diff=r['contribution']-prior if prior is not None else None)
    csv_write(root/'stage14_quadrant_decomposition.csv',quadrants)
    write_json(root/'stage14_attention_diagnostics.json',diagnostics)
    if per: csv_write(root/'stage14_intervention_metrics.csv',per)
