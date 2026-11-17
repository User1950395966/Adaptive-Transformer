"""RPSA data contracts, train-only thresholds, and supervised targets."""
import json, random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from common import ROOT, read_rgb, sha256
from rpsa_model import prior_maps

def load_rows():
    manifest=ROOT/'manifests/rain200l_v1/pairs.jsonl'; rows=[json.loads(x) for x in manifest.read_text().splitlines()]
    train=[r for r in rows if r['project_split']=='train']; dev=[r for r in rows if r['project_split']=='dev']
    if len(train)!=1620 or len(dev)!=180 or len({r['scene_id'] for r in dev})!=30: raise ValueError('Rain200L contract')
    for r in train+dev:
        for k in ('input','gt'):
            if sha256(ROOT/'datasets/Rain200L'/r[k+'_path'])!=r[k]['sha256']: raise ValueError('dataset hash changed')
    return manifest,rows,train,dev

def phi_raw(x):
    hp=x-F.avg_pool2d(x,3,1,1); return hp.abs().mean(1,True),hp.std(1,unbiased=False,keepdim=True)/(hp.abs().mean(1,True)+1e-6)

def compute_thresholds(train, sample_stride=4):
    hp_vals=[];cc_vals=[]
    for r in train:
        x=torch.from_numpy(read_rgb(ROOT/'datasets/Rain200L'/r['input_path']).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)
        hp,cc=phi_raw(x);hp_vals.append(hp[...,::sample_stride,::sample_stride].flatten().numpy());cc_vals.append(cc[...,::sample_stride,::sample_stride].flatten().numpy())
    hp=np.concatenate(hp_vals);cc=np.concatenate(cc_vals)
    return {'phi_hp':float(np.quantile(hp,.95)),'phi_cc':float(np.quantile(cc,.95)),'estimator':'all 1620 train pairs, deterministic 4x4 pixel subsample for bounded-memory quantile','train_pairs':len(train),'quantile':.95}

def residual_targets(inp,gt,thresholds):
    r=(inp-gt).abs().mean(1,keepdim=True)/float(thresholds['tau_r']); r=r.clamp(0,1)
    mu=F.avg_pool2d(r,3,1,1); u=(F.avg_pool2d(r*r,3,1,1)-mu*mu).clamp_min(0).sqrt()
    return r,u

def compute_target_thresholds(train, sample_stride=4):
    rv=[];uv=[]
    for row in train:
        x=torch.from_numpy(read_rgb(ROOT/'datasets/Rain200L'/row['input_path']).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)
        y=torch.from_numpy(read_rgb(ROOT/'datasets/Rain200L'/row['gt_path']).astype(np.float32)/255).permute(2,0,1).unsqueeze(0)
        r=(x-y).abs().mean(1,True);mu=F.avg_pool2d(r,3,1,1);u=(F.avg_pool2d(r*r,3,1,1)-mu*mu).clamp_min(0).sqrt();rv.append(r[...,::sample_stride,::sample_stride].flatten().numpy());uv.append(u[...,::sample_stride,::sample_stride].flatten().numpy())
    return {'tau_r':float(np.quantile(np.concatenate(rv),.95)),'tau_u':float(np.quantile(np.concatenate(uv),.95)),'quantile':.95,'train_pairs':len(train),'estimator':'all 1620 train pairs, deterministic 4x4 pixel subsample'}

def sample_batch(rows,batch,patch,rng):
    xs=[];ys=[]
    for _ in range(batch):
        row=rows[rng.randrange(len(rows))];a=read_rgb(ROOT/'datasets/Rain200L'/row['input_path']);b=read_rgb(ROOT/'datasets/Rain200L'/row['gt_path']);h,w=a.shape[:2];yy=rng.randrange(h-patch+1);xx=rng.randrange(w-patch+1);a=a[yy:yy+patch,xx:xx+patch];b=b[yy:yy+patch,xx:xx+patch];rot=rng.randrange(4);flip=rng.randrange(2);a=np.rot90(a,rot);b=np.rot90(b,rot)
        if flip:a=np.flip(a,1);b=np.flip(b,1)
        xs.append(torch.from_numpy(np.ascontiguousarray(a)).permute(2,0,1).float()/255);ys.append(torch.from_numpy(np.ascontiguousarray(b)).permute(2,0,1).float()/255)
    return torch.stack(xs),torch.stack(ys)
