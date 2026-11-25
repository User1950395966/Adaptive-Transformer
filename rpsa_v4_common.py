"""Frozen quadrants, valid domains and paired-scene summaries for RPSA v4."""
import csv, hashlib, json, subprocess
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from common import ROOT, pad_input, sha256, write_json
from rpsa_v3_common import image, config, sobel, residual_target, csv_write

RUN=ROOT/'runs/rpsa_v4_query_20261124'
DOC=Path('/root/autodl-fs/adaptive_transformer/revision/RPSA_v4_20261124')
STATE=Path('/root/autodl-fs/adaptive_transformer/Project_State.md')
QUADS=['RH_SH','RH_SL','RL_SH','RL_SL']
CONDITIONS=['C00','C10','C01','C11','CM1','CD1']
SEEDS=[20261124,20261125]


def state(title,body):
    with STATE.open('a') as f:f.write('\n\n## '+datetime.now(timezone.utc).strftime('%Y-%m-%d')+'｜RPSA v4 '+title+'\n\n'+body+'\n')


def digest(t):
    if torch.is_tensor(t):t=t.detach().cpu().contiguous().numpy()
    return hashlib.sha256(t.tobytes()).hexdigest()


def valid_grid(h,w,padded,shape):
    m=torch.zeros((1,1,*padded),device='cuda' if torch.cuda.is_available() else 'cpu')
    m[...,:h,:w]=1
    return F.interpolate(m,size=shape,mode='area')==1


def quadrants(r,s,valid,thresholds,feature=False):
    hi_r=r>thresholds['t_Rf' if feature else 't_R'];hi_s=s>thresholds['t_Sf' if feature else 't_S']
    return dict(zip(QUADS,[valid&hi_r&hi_s,valid&hi_r&~hi_s,valid&~hi_r&hi_s,valid&~hi_r&~hi_s]))


def gt_maps(x,y,shape,thresholds):
    h,w=y.shape[-2:];xp,_=pad_input(x);yp,_=pad_input(y)
    # Native Sobel first, padding second: target edges must not depend on inference padding.
    rr,_=residual_target(x,y,config()['targets'])
    tau_s=float(json.loads((ROOT/'runs/rpsa_v3_20261120/V2/thresholds.json').read_text())['tau_s'])
    ss=(sobel(y)/tau_s).clamp(0,1)
    rp,_=pad_input(rr);sp,_=pad_input(ss)
    rf=F.interpolate(rp,size=shape,mode='area');sf=F.interpolate(sp,size=shape,mode='area')
    vf=valid_grid(h,w,xp.shape[-2:],shape)
    full=quadrants(rr,ss,torch.ones_like(rr,dtype=torch.bool),thresholds)
    feat=quadrants(rf,sf,vf,thresholds,True)
    return {'rgb':F.interpolate(xp-yp,size=shape,mode='area'),'r':rf,'s':sf,'valid':vf,'full':full,'feature':feat}


def boot(x):
    x=np.asarray(x,float);x=x[np.isfinite(x)]
    if not len(x):return {'mean':None,'lo95':None,'hi95':None,'n':0}
    ids=np.random.default_rng(20261124).integers(0,len(x),(10000,len(x)))
    v=x[ids].mean(1)
    return dict(mean=float(x.mean()),lo95=float(np.quantile(v,.025)),hi95=float(np.quantile(v,.975)),n=len(x))


def corr(a,b,rank=False):
    a=np.asarray(a,float).ravel();b=np.asarray(b,float).ravel()
    if a.size<2 or np.ptp(a)==0 or np.ptp(b)==0:return None
    if rank:a=rankdata(a);b=rankdata(b)
    a=a-a.mean();b=b-b.mean()
    return float(np.dot(a,b)/np.sqrt(np.dot(a,a)*np.dot(b,b)))


def residual_rows(pred,target,masks,fields):
    pred=np.asarray(pred,dtype=np.float64);target=np.asarray(target,dtype=np.float64)
    rows=[]
    for q,mask in masks.items():
        mask=np.asarray(mask,bool);n=int(mask.sum())
        a=pred[:,mask];b=target[:,mask]
        for ch in ['RGB','R','G','B']:
            aa=a if ch=='RGB' else a[['R','G','B'].index(ch)]
            bb=b if ch=='RGB' else b[['R','G','B'].index(ch)]
            e=aa-bb
            row={**fields,'grid':'native_half','quadrant':q,'channel':ch,'valid_count':n,'value_count':int(aa.size),
                 'mae':float(abs(e).mean()) if n else None,'mse':float((e*e).mean()) if n else None,
                 'bias':float(e.mean()) if n else None,'pred_mean':float(aa.mean()) if n else None,
                 'target_mean':float(bb.mean()) if n else None,'pred_std':float(aa.std()) if n else None,
                 'target_std':float(bb.std()) if n else None,'negative_fraction':float((aa<0).mean()) if n else None,
                 'pearson':corr(aa,bb) if n else None,'spearman':corr(aa,bb,True) if n else None,
                 'corr_valid_n':int(aa.size) if n and np.ptp(aa)>0 and np.ptp(bb)>0 else 0,
                 'na_reason':'empty_region' if not n else ('constant_prediction_or_target' if np.ptp(aa)==0 or np.ptp(bb)==0 else '')}
            if n and ch=='RGB':
                k=max(1,round(n*.2));pa=abs(a).mean(0);ta=abs(b).mean(0)
                ix=np.argsort(-pa,kind='stable')[:k];iy=np.argsort(-ta,kind='stable')[:k]
                row['magnitude_hit20']=None if np.ptp(pa)==0 else float(np.intersect1d(ix,iy).size/k)
            else:row['magnitude_hit20']=None
            rows.append(row)
    return rows


def quadrant_rows(rgb,gt,base,t1,normal,masks,fields):
    rgb=rgb.astype(np.float64);gt=gt.astype(np.float64);base=base.astype(np.float64)
    e=rgb-gt;e0=base-gt;d=rgb-base
    count=rgb.shape[-2]*rgb.shape[-1];rows=[]
    for q,mask in masks.items():
        mask=np.asarray(mask,bool);n=int(mask.sum());sse=float((e[:,mask]**2).sum());den=3*n
        cross=float((2*e0[:,mask]*d[:,mask]).sum());energy=float((d[:,mask]**2).sum())
        base_sse=float((e0[:,mask]**2).sum())
        t1_sse=float(((t1.astype(np.float64)-gt)[:,mask]**2).sum())
        normal_sse=float(((normal.astype(np.float64)-gt)[:,mask]**2).sum())
        rows.append({**fields,'quadrant':q,'valid_count':n,'fraction':n/count,'sse':sse,'mse':sse/den if n else None,
            'mae':float(abs(e[:,mask]).mean()) if n else None,'bias':float(e[:,mask].mean()) if n else None,
            'contribution':sse/(3*count),'delta_T0_contribution':(sse-base_sse)/(3*count),
            'delta_T1_contribution':(sse-t1_sse)/(3*count),'delta_T2_contribution':(sse-normal_sse)/(3*count),
            'delta_T0_mse':(sse-base_sse)/den if n else None,'delta_T1_mse':(sse-t1_sse)/den if n else None,
            'delta_T2_mse':(sse-normal_sse)/den if n else None,'cross_term':cross/den if n else None,'energy':energy/den if n else None,
            'cross_contribution':cross/(3*count),'energy_contribution':energy/(3*count),
            'output_mae_to_T2':float(abs((rgb-normal)[:,mask]).mean()) if n else None,
            'identity_error':abs((cross+energy)-(sse-base_sse))/(3*count),'na_reason':'' if n else 'empty_region'})
    return rows


def scene_rows(rows,keys,weighted_region=False):
    groups={}
    for z in rows:groups.setdefault(tuple(z[k] for k in ['scene_id']+keys),[]).append(z)
    out=[]
    for key,vals in groups.items():
        r=dict(zip(['scene_id']+keys,key));r['images']=len(vals)
        for name,v in vals[0].items():
            if name in r or name in ('sample_id','na_reason','output_sha256'):continue
            xs=[z[name] for z in vals if isinstance(z.get(name),(int,float)) and z[name] is not None]
            if xs:r[name]=float(np.mean(xs))
        if weighted_region:
            n=sum(v['valid_count'] for v in vals);r['valid_count']=n
            for name in ['mse','mae','bias','cross_term','energy','delta_T0_mse','delta_T1_mse','delta_T2_mse','output_mae_to_T2']:
                r[name]=sum(v[name]*v['valid_count'] for v in vals if v.get(name) is not None)/n if n else None
        out.append(r)
    return out


def csv_union(path,rows):
    rows=list(rows)
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    csv_write(path,[{k:r.get(k) for k in keys} for r in rows])
