"""Execute one RPSA v3 gate at a time, retaining complete audit records."""
import argparse
import itertools
import json
import random
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter

from common import pad_input, write_json, sha256
from rpsa_common import sample_batch, residual_targets as legacy_targets
from rpsa_model import state_hash, prior_maps
from rpsa_v3_common import *


def sid(row):
    return row['sample_id'].replace('/', '_')


def finish(out, summary):
    write_json(out/'summary.json', summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('bootstrap','per_scene')}, ensure_ascii=False), flush=True)


def v0(out):
    _, _, train, dev = load_rows()
    cfg = config()
    model, pred, feat, handle = models()
    init_backbone = state_hash(model)
    (out/'maps').mkdir()
    per = []
    targets = {}
    with torch.inference_mode():
        for i, row in enumerate(dev):
            x = image(row,'input').cuda()
            xp, _ = pad_input(x)
            model(xp)
            rh, uh = pred(feat['x'], *prior_maps(xp,cfg['thresholds']))
            # GT is opened after all predicted maps have been constructed.
            y = image(row,'gt')
            yp, _ = pad_input(y.cuda())
            rs, us = residual_target(xp, yp, cfg['targets'])
            r = array(rs)
            p = array(up(rh, r.shape))
            hp, cc = prior_maps(xp,cfg['thresholds'])
            np.savez_compressed(out/'maps'/f'{sid(row)}.npz',r_hat=array(rh),u_hat=array(uh),
                r_full=p,u_full=array(up(uh,r.shape)),r_star=r,u_star=array(us),
                phi_hp=array(hp),phi_cc=array(cc))
            k = int(.2*r.size)
            legacy_hit = np.intersect1d(np.argpartition(p.ravel(),-k)[-k:],np.argpartition(r.ravel(),-k)[-k:]).size/k
            per.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],
                        'rho_r':corr(p,r),'legacy_hit20_r':float(legacy_hit),
                        'r_mae':float(np.abs(p-r).mean()),'finite':int(np.isfinite(p).all() and np.isfinite(array(uh)).all())})
            targets.setdefault(row['scene_id'],[]).append((row['sample_id'],y.numpy(),r))
            if (i+1)%30==0: print(f'V0 {i+1}/180',flush=True)
    handle.remove()
    pair = []
    for scene, arr in targets.items():
        for a,b in itertools.combinations(arr,2):
            pair.append({'scene_id':scene,'pair_a':a[0],'pair_b':b[0],
                         'clean_pixels_equal':int(np.array_equal(a[1],b[1])), 'gt_residual_spearman':corr(a[2],b[2])})
    scenes = group(per)
    gt_scenes = group(pair)
    old=json.loads((OLD/'finalize/summary.json').read_text())['means']
    rho_mean=np.mean([z['rho_r'] for z in scenes]); hit_mean=np.mean([z['legacy_hit20_r'] for z in scenes])
    checks={'450_clean_gt_pairs_identical':len(pair)==450 and all(z['clean_pixels_equal'] for z in pair),
            'old_rho_reproduced':bool(abs(rho_mean-old['rho_r'])<=1e-7),
            'old_hit_reproduced':bool(abs(hit_mean-old['hit_r'])<=1e-7),
            'gt_residual_rho_approximately_007':bool(abs(np.mean([z['gt_residual_spearman'] for z in gt_scenes])-.007)<.002),
            'backbone_unchanged':init_backbone==state_hash(model),
            'predictor_hash_matches_saved':state_hash(pred)==json.loads((OLD/'training.json').read_text())['predictor_final_hash']}
    csv_write(out/'per_image.csv',per);csv_write(out/'per_scene.csv',scenes)
    csv_write(out/'gt_target_per_pair.csv',pair);csv_write(out/'gt_target_per_scene.csv',gt_scenes)
    finish(out,{'stage':'V0','judgment':'pass' if all(checks.values()) else 'fail','checks':checks,
                'updates':0,'images':180,'scenes':30,'gt_pairs':450,'rho_r':float(rho_mean),'hit20_r':float(hit_mean),
                'gt_residual_spearman':boot([z['gt_residual_spearman'] for z in gt_scenes]),
                'sealed_test_used':False})


def v1(out):
    assert json.loads((RUN/'V0/summary.json').read_text())['judgment']=='pass'
    _,_,_,dev=load_rows()
    per=[];bins=[]
    for i,row in enumerate(dev):
        with np.load(RUN/'V0/maps'/f'{sid(row)}.npz') as z:
            for target in ('r','u'):
                truth=z[target+'_star']; pred=z[target+'_full']
                sources={'predictor':pred,'block_shuffle':shuffle(pred),'constant':np.full_like(pred,float(pred.mean())),
                         'input_high_frequency':z['phi_hp'],'channel_consistency':z['phi_cc']}
                for source,p in sources.items():
                    metrics,cal=map_metrics(p,truth,source=='constant')
                    key={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'target':target,'source':source}
                    per.append({**key,**metrics})
                    bins.extend({**key,**b} for b in cal)
        if (i+1)%30==0: print(f'V1 {i+1}/180',flush=True)
    scenes=group(per,('scene_id','target','source'))
    summary=summarize(scenes,('target','source'))
    pr=[z for z in scenes if z['target']=='r' and z['source']=='predictor']
    sh=[z for z in scenes if z['target']=='r' and z['source']=='block_shuffle']
    positive=sum(z['high_low_target']>0 for z in pr)
    checks={'rain_fidelity_ge_040':np.mean([z['spearman'] for z in pr])>=.40,
            'hit20_gain_ge_005':np.mean([z['hit20'] for z in pr])-.20>=.05,
            'shuffle_rho_gap_ge_010':np.mean([z['spearman'] for z in pr])-np.mean([z['spearman'] for z in sh])>=.10,
            'positive_scenes_ge_24':positive>=24,'finite_training_and_inference':True}
    csv_write(out/'per_image.csv',per);csv_write(out/'per_scene.csv',scenes);csv_write(out/'calibration10.csv',bins)
    finish(out,{'stage':'V1','judgment':'pass' if all(checks.values()) else 'fail','checks':{k:bool(v) for k,v in checks.items()},
                'positive_high_minus_low_scenes':positive,'bootstrap':summary,'predictor_updates':0,
                'predictor_hash':json.loads((OLD/'training.json').read_text())['predictor_final_hash'],
                'uncertainty_note':'u_star follows v3 normalized/clipped definition; saved u_hat was trained by v2 against unnormalized local std. No retraining permitted.',
                'means':{k:summary['r/predictor'][k]['mean'] for k in summary['r/predictor']},'sealed_test_used':False})


def v2(out):
    assert json.loads((RUN/'V1/summary.json').read_text())['judgment']=='pass'
    _,_,train,dev=load_rows()
    # Exact all-train-pixel p95, with six rain-pair repeats retained.
    cache={};vals=[]
    for row in train:
        if row['scene_id'] not in cache:
            cache[row['scene_id']]=array(sobel(image(row,'gt'))).ravel()
        vals.append(cache[row['scene_id']])
    vals=np.concatenate(vals)
    tau=float(np.quantile(vals,.95)); del vals,cache
    write_json(out/'thresholds.json',{'tau_s':tau,'train_pairs':len(train),'pixels':'all native pixels in all 1620 train GT images, repeated per pair','quantile':.95,'sobel':'per-channel absolute gx+gy THEN channel mean; zero pad; kernel /8'})
    model,_,feat,handle=models()
    basehash=state_hash(model)
    setup(STRUCTURE_SEED) # Immediately before new-head construction, never reset by model factory.
    pred=StructurePredictor().cuda().train();init=state_hash(pred)
    torch.save({'torch_cpu':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all(),'python':random.getstate(),'numpy':np.random.get_state()},out/'rng_initial.pth')
    opt=torch.optim.AdamW(pred.parameters(),lr=1e-3,weight_decay=1e-4)
    rng=random.Random(STRUCTURE_SEED);logs=[]
    for step in range(1,501):
        x,y=sample_batch(train,8,128,rng);x=x.cuda();y=y.cuda()
        with torch.no_grad():model(x)
        prediction=pred(feat['x'],sobel(x));target=F.interpolate((sobel(y)/tau).clamp(0,1),size=prediction.shape[-2:],mode='area')
        loss=F.l1_loss(prediction,target);opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(pred.parameters(),1.)
        if not torch.isfinite(loss) or not torch.isfinite(gn):raise ValueError('V2 nonfinite loss/gradient')
        opt.step();logs.append({'update':step,'loss':float(loss),'gradient_norm':float(gn)})
        if step%100==0: print(f'V2 update {step}/500 loss={float(loss):.6f}',flush=True)
    final=state_hash(pred)
    torch.save({'params':pred.state_dict(),'tau_s':tau,'seed':STRUCTURE_SEED,'initial_hash':init,'final_hash':final,'optimizer':opt.state_dict(),'updates':500},out/'structure_predictor.pth')
    csv_write(out/'training.csv',logs);pred.eval();per=[];pairs=[];maps={};(out/'maps').mkdir()
    cfg=config()
    with torch.inference_mode():
        for i,row in enumerate(dev):
            x=image(row,'input').cuda();xp,_=pad_input(x);model(xp)
            sh=pred(feat['x'],sobel(xp));p=array(up(sh,xp.shape[-2:]));edge=array(sobel(xp))
            phi=prior_maps(xp,cfg['thresholds'])
            y=image(row,'gt').cuda();yp,_=pad_input(y)
            truth=array((sobel(yp)/tau).clamp(0,1))
            sources={'predictor':p,'block_shuffle':shuffle(p),'constant':np.full_like(p,float(p.mean())),
                     'input_sobel':np.clip(edge/tau,0,1),'input_high_frequency':array(phi[0]),
                     'channel_consistency':array(phi[1]),'strong_smooth':gaussian_filter(p,sigma=8,mode='reflect')}
            for source,a in sources.items():
                scores,_=map_metrics(a,truth,source=='constant')
                scores.update(spatial(a))
                scores['proxy_overlap20']=float((topmask(a)&topmask(sources['input_sobel'])).sum()/topmask(a).sum()) if source!='constant' else .2
                per.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'source':source,**scores})
            maps.setdefault(row['scene_id'],[]).append({'sample_id':row['sample_id'],'predictor':p,'block_shuffle':shuffle(p,seed=SEED+i),
                                                     'block_shuffle_shared':shuffle(p),'gt':truth,'input_sobel':sources['input_sobel']})
            np.savez_compressed(out/'maps'/f'{sid(row)}.npz',s_hat=array(sh),s_star=truth)
            if (i+1)%30==0:print(f'V2 eval {i+1}/180',flush=True)
    handle.remove()
    for scene, arr in maps.items():
        for a,b in itertools.combinations(arr,2):
            for source in ('predictor','block_shuffle','block_shuffle_shared','gt','input_sobel'):
                pairs.append({'scene_id':scene,'pair_a':a['sample_id'],'pair_b':b['sample_id'],'source':source,'spearman':corr(a[source],b[source])})
    scenes=group(per,('scene_id','source')); ps=group(pairs,('scene_id','source'));summary=summarize(scenes,('source',));cross=summarize(ps,('source',))
    sp=summary['predictor']; sm=summary['strong_smooth']
    checks={'fidelity_ge_040':sp['spearman']['mean']>=.40,'cross_rain_ge_040':cross['predictor']['spearman']['mean']>=.40,
            'cross_rain_shuffle_gap_ge_010':cross['predictor']['spearman']['mean']-cross['block_shuffle']['spearman']['mean']>=.10,
            'hit20_gain_random_ge_005':sp['hit20']['mean']-.20>=.05,
            'gradient_above_strong_smooth':sp['gradient_energy']['mean']>sm['gradient_energy']['mean'],
            'spectrum_above_strong_smooth':sp['high_frequency_ratio']['mean']>sm['high_frequency_ratio']['mean'],
            'variance_nonconstant':sp['variance']['mean']>1e-8,'backbone_unchanged':state_hash(model)==basehash}
    csv_write(out/'per_image.csv',per);csv_write(out/'per_scene.csv',scenes);csv_write(out/'cross_rain_per_pair.csv',pairs);csv_write(out/'cross_rain_per_scene.csv',ps)
    finish(out,{'stage':'V2','judgment':'pass' if all(checks.values()) else 'fail','checks':{k:bool(v) for k,v in checks.items()},
                'initial_hash':init,'final_hash':final,'backbone_initial_hash':basehash,'backbone_final_hash':state_hash(model),
                'bootstrap':summary,'cross_rain_bootstrap':cross,'means':{k:v['mean'] for k,v in sp.items()},
                'cross_rain_mean':cross['predictor']['spearman']['mean'],'sealed_test_used':False})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['V0','V1','V2']);args=ap.parse_args()
    setup(STRUCTURE_SEED if args.stage=='V2' else SEED)
    out=RUN/args.stage;out.mkdir(parents=True,exist_ok=False)
    write_json(out/'receipt.json',receipt(args.stage,STRUCTURE_SEED if args.stage=='V2' else SEED))
    try:
        globals()[args.stage.lower()](out)
    except BaseException:
        write_json(out/'failure.json',{'traceback':traceback.format_exc(),'sealed_test_used':False})
        raise
if __name__=='__main__':main()
