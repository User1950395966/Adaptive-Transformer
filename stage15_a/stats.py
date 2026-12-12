import csv, json, hashlib
from pathlib import Path
import numpy as np
from .data import RUN

FIELDS=('lpips','psnr','ssim','mse')
SEED=20261210; N=10000

def scene_matrix(path):
    rows=list(csv.DictReader(Path(path).open()))
    assert len(rows)==180 and len({r['sample_id'] for r in rows})==180
    groups={}
    for r in rows: groups.setdefault(r['scene_id'],[]).append([float(r[k]) for k in FIELDS])
    assert len(groups)==30 and all(len(v)==6 for v in groups.values())
    keys=tuple(sorted(groups)); return keys,np.array([np.mean(groups[k],0) for k in keys])

def effect(a,b):
    return np.array([a[0]-b[0],100*(b[0]-a[0])/b[0],a[1]-b[1],a[2]-b[2],a[3]/b[3]-1])
def summarize(p, d):
    return {n:dict(point=float(x),q025=float(np.quantile(y,.025)),q05=float(np.quantile(y,.05)),q95=float(np.quantile(y,.95)),q975=float(np.quantile(y,.975)),q99=float(np.quantile(y,.99))) for n,x,y in zip(('lpips_diff','lpips_gain_pct','psnr_diff','ssim_diff','mse_rel'),p,d.T)}

def build():
    models={}
    for root in [RUN/'tracks', Path('/root/autodl-tmp/adaptive_transformer/runs/stage14_d3ast_v1_1/verified_rebuild/tracks')]:
      if not root.exists(): continue
      for p in root.glob('*/*/final_dev.csv'):
        seed,kind=p.parent.parent.name,p.parent.name
        keys,m=scene_matrix(p); models[(seed,kind)]=m
    assert all(k in models for k in [('100',x) for x in ('M0','M2','M3','M_L1','M1','M2_dense','M_aux','M3_keyOnly','M3_noCC','M3_noCond','M3_noKey')])
    for s in ('101','102'):
      assert all((s,x) in models for x in ('M0','M2','M3'))
    draws=np.random.default_rng(SEED).integers(0,30,(N,30))
    labels=[]
    labels += [('100','M2','M2_dense'),('100','M3_keyOnly','M_aux'),('100','M3','M3_noKey'),('100','M3','M3_noCC'),('100','M3','M3_noCond')]
    labels += [('100',a,b) for a,b in [('M_aux','M2'),('M3','M_aux'),('M3_keyOnly','M2'),('M3_keyOnly','M0'),('M0','M_L1'),('M1','M0'),('M2','M0'),('M3','M0'),('M3','M2'),('M3','M_L1'),('M2_dense','M0'),('M3_keyOnly','M0'),('M3_keyOnly','M2'),('M3_keyOnly','M3'),('M3_noCC','M0'),('M3_noCC','M2'),('M3_noCC','M3'),('M3_noCond','M0'),('M3_noCond','M2'),('M3_noCond','M3'),('M3_noKey','M0'),('M3_noKey','M2'),('M3_noKey','M3')]]
    for s in ('101','102'): labels += [(s,a,b) for a,b in [('M3','M0'),('M3','M2')]]
    out={'seed':SEED,'resamples':N,'comparisons':{}}
    for s,a,b in labels:
      x,y=models[(s,a)],models[(s,b)]; p=effect(x.mean(0),y.mean(0)); d=np.array([effect(x[ix].mean(0),y[ix].mean(0)) for ix in draws]); out['comparisons'][f'{s}:{a}-{b}']=summarize(p,d)
    # cross seed primary confirmations
    for a,b in [('M3','M0'),('M3','M2')]:
      ps=[]; ds=[]
      for s in ('100','101','102'):
        x,y=models[(s,a)],models[(s,b)]; ps.append(effect(x.mean(0),y.mean(0))); ds.append(np.array([effect(x[ix].mean(0),y[ix].mean(0)) for ix in draws]))
      out['comparisons'][f'cross:{a}-{b}']=summarize(np.mean(ps,0),np.mean(ds,0))
    # interaction M3-noCC-noCond+keyOnly, scene-level LPIPS
    ms=[models[('100',k)] for k in ('M3','M3_noCC','M3_noCond','M3_keyOnly')]
    p=(ms[0]-ms[1]-ms[2]+ms[3]).mean(0); d=np.array([(ms[0][ix]-ms[1][ix]-ms[2][ix]+ms[3][ix]).mean(0) for ix in draws])
    out['interaction_100_M3_noCC_noCond_keyOnly']=summarize(p,d)
    json.dump(out,open(RUN/'stage15a_paired_contrasts.json','w'),indent=2)
    return out
if __name__=='__main__': build()
