"""Offline Oracle amplitude utility diagnostic for E6-v1."""
import csv, json, math, shutil
from pathlib import Path
import numpy as np
import torch

from rgb_correction_v1_core import ROOT, STATE, QUADS, digest, image, setup, sha256
from rgb_correction_v1_e4_core import rows, load_cal
from rgb_correction_v1_e5_train import CurrentCache, checkpoint_read
from rgb_correction_v1_e5_zero import metric_model
from rgb_correction_v1_core import CorrectionHead
from rgb_correction_v1_evaluate import csv_write

RUN = ROOT / 'runs/rgb_correction_v1_E6_20261204'
DOC = Path('/root/autodl-fs/adaptive_transformer/12_E6_先验充分训练与校正效用_20261204')
OUT = DOC / 'E6-v1_Oracle效用诊断'
PARENTS = {s: ROOT / f'runs/rgb_correction_v1_E5_20261203/E5_A/0/{s}/checkpoint_10000.pth' for s in (401,402,403)}
ALPHAS = [-0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False))

def main():
    setup(20261204)
    train, dev = rows()
    dev = sorted(dev, key=lambda r:r['sample_id'])
    cache = CurrentCache(train, dev, load_cal())
    metric = metric_model()
    OUT.mkdir(parents=True, exist_ok=True)
    rows_out=[]
    for seed, parent in PARENTS.items():
        saved = checkpoint_read(parent)
        head = CorrectionHead(seed).cuda(); head.load_state_dict(saved['head'], strict=True); head.eval()
        seed_rows=[]
        with torch.no_grad():
            for idx, row in enumerate(dev,1):
                
                if hasattr(cache,'aligned'):
                    z,b,_ = cache.aligned(row, ('zero','zero'))
                else:
                    z,b = None,None
                if z is None:
                    from rgb_correction_v1_e4_fastcache import aligned_tensors
                    z,b = aligned_tensors(cache,row,('zero','zero'))
                y = image(row,'gt').cuda()
                h,w = b.shape[-2:]
                ry, rx = max(0,(h-128)//2), max(0,(w-128)//2)
                zc=z[...,ry:ry+128,rx:rx+128]; bc=b[...,ry:ry+128,rx:rx+128]; yc=y[...,ry:ry+128,rx:rx+128]
                delta=head(zc)
                # fixed 32x32 patches with stride 16: 7x7 = 49 patches per image
                patches=[]
                for py in range(0,97,16):
                    for px in range(0,97,16):
                        patches.append((py,px))
                base_patch=torch.cat([bc[...,py:py+32,px:px+32] for py,px in patches])
                gt_patch=torch.cat([yc[...,py:py+32,px:px+32] for py,px in patches])
                d_patch=torch.cat([delta[...,py:py+32,px:px+32] for py,px in patches])
                alpha_metrics=[]
                for alpha in ALPHAS:
                    pred=(base_patch+alpha*d_patch).clamp(0,1)
                    mse=((pred-gt_patch)**2).flatten(1).mean(1)
                    lp=metric(pred,gt_patch,normalize=True).flatten()
                    combo=mse/cache.cal['M0']+0.10*lp/cache.cal['P0']
                    for j,(py,px) in enumerate(patches):
                        alpha_metrics.append((alpha,j,float(mse[j]),float(lp[j]),float(combo[j])))
                for j,(py,px) in enumerate(patches):
                    vals=[r for r in alpha_metrics if r[1]==j]
                    zero=next(r for r in vals if r[0]==0.0); one=next(r for r in vals if r[0]==1.0)
                    best=min(vals,key=lambda r:r[4]); best_mse=min(vals,key=lambda r:r[2])
                    d=d_patch[j:j+1]; g=(gt_patch[j:j+1]-base_patch[j:j+1])
                    alpha_mse=float((d*g).flatten().sum()/(d.square().flatten().sum()+1e-12)); alpha_mse=float(np.clip(alpha_mse,-0.5,1.5))
                    u1=zero[4]-one[4]; tol=max(10e-8,0.01*zero[4])
                    if u1 > tol and best[0] >= 0.75: label='useful'
                    elif abs(u1) <= tol: label='neutral'
                    elif best[0] < 1.0-tol: label='over_correction'
                    else: label='harmful'
                    # signed residual and local feature summaries are post-hoc diagnostics only
                    residual=(yc[...,py:py+32,px:px+32]- (bc[...,py:py+32,px:px+32]+d_patch[j:j+1])).abs().mean()
                    scene=row['scene_id']
                    rec=dict(seed=seed,sample_id=row['sample_id'],scene_id=scene,region_y=ry,region_x=rx,patch_y=py,patch_x=px,
                             alpha_1_utility=float(u1),alpha_1_mse_utility=float(zero[2]-one[2]),best_alpha=float(best[0]),best_combo=float(best[4]),best_mse_alpha=float(best_mse[0]),alpha_mse_closed=float(alpha_mse),
                             baseline_combo=float(zero[4]),baseline_mse=float(zero[2]),alpha_1_combo=float(one[4]),alpha_1_mse=float(one[2]),tol_combo=float(tol),remaining_abs_error=float(residual),
                             rain_score=float(zc[:,108].mean()),structure_score=float(zc[:,109].mean()),label=label,
                             quadrant='unknown')
                    rows_out.append(rec); seed_rows.append(rec)
                if idx%30==0: print('Oracle',seed,idx,'/180',flush=True)
        csv_write(OUT/f'oracle_seed_{seed}.csv',seed_rows)
    # Attach quadrants using frozen region cache masks where available.
    reg=ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache'
    for rec in rows_out:
        p=reg/(rec['sample_id'].replace('/','_')+'.npz')
        if p.exists():
            with np.load(p) as d:
                ids=d['full_quadrant_ids']; y,x=rec['region_y'],rec['region_x']; py,px=rec['patch_y'],rec['patch_x']
                q=int(np.bincount(ids[y+py:y+py+32,x+px:x+px+32].reshape(-1),minlength=4).argmax()); rec['quadrant']=QUADS[q]
    csv_write(OUT/'oracle_all.csv',rows_out)
    def mean(k, subset): return float(np.mean([r[k] for r in subset])) if subset else float('nan')
    summary={'status':'complete','parent_checkpoints':{str(s):{'path':str(p),'sha256':sha256(p)} for s,p in PARENTS.items()},'seeds':[401,402,403],'images':180,'scenes':30,'patches_per_image':49,'alphas':ALPHAS,'gt_used':'offline labels/evaluation only','sealed_test_pixels_read':0,'oracle_is_deployment_method':False,'rows':len(rows_out),'labels':{l:sum(r['label']==l for r in rows_out) for l in ('useful','neutral','harmful','over_correction')},'quadrants':{q:{l:sum(r['quadrant']==q and r['label']==l for r in rows_out) for l in ('useful','neutral','harmful','over_correction')} for q in QUADS},'aggregate':{k:{'mean':mean(k,rows_out),'median':float(np.median([r[k] for r in rows_out]))} for k in ('alpha_1_utility','alpha_1_mse_utility','best_alpha','best_mse_alpha','alpha_mse_closed','remaining_abs_error')}}
    write_json(OUT/'summary.json',summary)
    lines=['# E6-v1 Oracle 效用诊断','',f'状态：`complete`；固定 E5-A step10000 无先验父模型，3 seed × 180 images × 49 patches = {len(rows_out):,} patches。','',f'候选 α：`{ALPHAS}`。标签仅用于离线诊断，GT 未进入部署输入；sealed test 读取 0。','', '| 标签 | 数量 |','|---|---:|']
    lines += [f'| {k} | {summary["labels"][k]} |' for k in ('useful','neutral','harmful','over_correction')]
    lines += ['', 'Oracle 结果不等同于最终恢复性能；下一阶段才可据此设计 scene-held-out Utility Predictor。', '', f'证据：`{OUT}`。']
    (OUT/'E6-v1_Oracle效用诊断报告.md').write_text('\n'.join(lines)+'\n')
    with STATE.open('a') as f:f.write(f'\n\n## 2026-12-06｜RGB校正v1 E6 Oracle 效用诊断\n\n- 固定 E5-A step10000 无先验父模型，完成 3 seed × 180 图 × 49 个 32×32 patch 的 α 网格诊断；输出 α=1 效用、α*、MSE-only α*、闭式 α、四象限和离线标签。\n- Oracle 目录：`{OUT}`；GT 仅用于离线评价，sealed test 读取 0；结果不作为部署性能。\n')

if __name__=='__main__': main()
