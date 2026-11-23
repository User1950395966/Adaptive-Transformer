"""V4 dev metrics and paired interventions from protocol-correct checkpoints only."""
import argparse
import concurrent.futures
import hashlib
import json
import multiprocessing
import traceback
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from common import build_model,load_checkpoint,pad_input,write_json
from metrics import evaluate
from evaluate_r0_lpips import manual_lpips
from rpsa_v3_common import *
from rpsa_v3_adapter import RPSAv3,module_hash
from rpsa_v3_components import VALID


def cpu_metrics(rgb,gt,rs,ss):
    metrics=evaluate(rgb,gt,'project_rgb_float')
    mse=(rgb.astype(np.float64)-gt.astype(np.float64))**2
    error=mse.mean(-1)
    masks={'high_r':topmask(rs),'low_r':topmask(-rs),'structure':topmask(ss)}
    masks['external']=~(masks['high_r']|masks['structure'])
    metrics.update({region+'_mse':float(error[mask].mean()) if mask.any() else 0. for region,mask in masks.items()})
    return metrics


def loaded(condition):
    model=RPSAv3(condition).cuda().eval().requires_grad_(False)
    saved=torch.load(VALID/condition/'final.pth',map_location='cpu',weights_only=False)
    model.load_state_dict(saved['state'],strict=True)
    assert module_hash(model.new_items())==saved['new_final_hash']
    model.adapter.collect=True
    return model


def run(out):
    _,_,_,dev=load_rows()
    models={c:loaded(c) for c in ['T1','T2','T3','T4','T5']}
    base=build_model(seed=None).cuda().eval().requires_grad_(False);load_checkpoint(base,CHECKPOINT)
    metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    gen=torch.Generator(device='cuda').manual_seed(SEED)
    aa=torch.rand(1,3,96,128,device='cuda',generator=gen)
    bb=torch.rand(1,3,96,128,device='cuda',generator=gen)
    with torch.inference_mode():
        automatic=float(metric(aa,bb,normalize=True))
        independent=float(manual_lpips(metric,2*aa-1,2*bb-1))
    if abs(automatic-independent)>1e-6:raise ValueError('LPIPS regression failed')
    write_json(out/'metric_regression.json',{'module':automatic,'independent':independent,'difference':abs(automatic-independent),
        'expected_frozen_T0_lpips':.0099504033,'normalization':'normalize=True','sealed_test_used':False})
    per=[];changes=[];keys=[];futures=[]
    names=['T0','T1','T2','T3','T4','T5','T6_oracle','T2_shuffle','T2_constant','T2_no_bg','T2_no_rain']
    # CPU metrics use the original locked metrics.evaluate function in parallel;
    # no SSIM port or approximation replaces the frozen implementation.
    with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
        with torch.inference_mode():
            for i,row in enumerate(dev):
                xp,padding=pad_input(image(row,'input').cuda())
                # First compute every deployable prediction without GT access.
                images={};records={};st={}
                images['T0']=base(xp)
                for c,m in models.items():
                    m.adapter.mode='normal';images[c]=m(xp)
                    st[c]=dict(m.adapter.stats)
                normal=images['T2']
                t2=models['T2']
                for mode in ['shuffle','constant','no_bg','no_rain']:
                    t2.adapter.mode=mode
                    images['T2_'+mode]=t2(xp)
                t2.adapter.mode='normal'
                # Explicit dev-only GT access after deployable outputs exist.
                y=image(row,'gt').cuda();yp,_=pad_input(y)
                rr,_=residual_target(xp,yp,config()['targets'])
                ss=(sobel(yp)/t2.tau_s).clamp(0,1)
                t2.adapter.oracle=(rr,ss);t2.adapter.mode='oracle'
                images['T6_oracle']=t2(xp)
                t2.adapter.mode='normal';t2.adapter.oracle=None
                h,w=y.shape[-2:]
                gt=y[0].permute(1,2,0).cpu().numpy()
                r=array(rr)[:h,:w];s=array(ss)[:h,:w]
                normal_raw=normal[...,:h,:w]
                for name in names:
                    raw=images[name][...,:h,:w];clamped=raw.clamp(0,1)
                    lp=float(metric(clamped,y,normalize=True))
                    rgb=clamped[0].permute(1,2,0).cpu().numpy()
                    basefields={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'condition':name,'lpips':lp,
                        'output_sha256':hashlib.sha256(rgb.tobytes()).hexdigest(),
                        'output_mae_to_T2':float((raw-normal_raw).abs().mean()),
                        'clamped_output_mae_to_T2':float((clamped-normal_raw.clamp(0,1)).abs().mean())}
                    if name in st:
                        basefields.update({k:st[name][k] for k in ['bg_norm','rain_norm','delta_norm']})
                    else:basefields.update({'bg_norm':0.,'rain_norm':0.,'delta_norm':0.})
                    fut=pool.submit(cpu_metrics,rgb,gt,r,s)
                    futures.append((fut,basefields))
                changes.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],
                    **{name+'_mae':float((images[name][...,:h,:w]-normal_raw).abs().mean()) for name in names if name!='T2'}})
                # Joint key/output audit at final T2 checkpoint on feature grid.
                ib,ir=st['T2']['bg_indices'].long().cuda(),st['T2']['rain_indices'].long().cuda()
                fh,fw=t2.adapter.outputs['r_hat'].shape[-2:]
                rfeat=F.interpolate(rr,size=(fh,fw),mode='area');sfeat=F.interpolate(ss,size=(fh,fw),mode='area')
                from rpsa_v3_adapter import windows
                rmask=torch.from_numpy(topmask(array(rfeat)).astype(np.float32)).to(xp.device)[None,None]
                smask=torch.from_numpy(topmask(array(sfeat)).astype(np.float32)).to(xp.device)[None,None]
                for branch,inds in [('bg',ib),('rain',ir)]:
                    z={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'branch':branch}
                    for key,mapping in [('rain_high_frac',rmask),('structure_high_frac',smask),('r_star',rfeat),('s_star',sfeat)]:
                        z[key]=float(windows(mapping,1).squeeze(-1).unsqueeze(-2).expand(1,-1,4,64,64).gather(-1,inds).mean())
                    keys.append(z)
                if (i+1)%15==0:
                    write_json(out/'progress.json',{'images':i+1,'total':180,'cpu_metric_tasks':len(futures),'sealed_test_used':False})
                    csv_write(out/'intervention_per_image.csv',changes)
                    print('V4 endpoint',i+1,'/180',flush=True)
        for i,(future,fields) in enumerate(futures):
            per.append({**fields,**future.result()})
            if (i+1)%330==0:print('metric records',i+1,'/',len(futures),flush=True)
    scenes=group(per,('scene_id','condition'),exclude=('sample_id','output_sha256'))
    change_scene=group(changes)
    key_scene=group(keys,('scene_id','branch'))
    by={c:{z['scene_id']:z for z in scenes if z['condition']==c} for c in names}
    contrasts=[]
    for scene in sorted(by['T2']):
        a=by['T2'][scene];b=by['T1'][scene]
        contrasts.append({'scene_id':scene,
            'T2_minus_T1_high_r_mse':a['high_r_mse']-b['high_r_mse'],
            'T2_minus_T1_low_r_mse':a['low_r_mse']-b['low_r_mse'],
            'T2_minus_T1_structure_mse':a['structure_mse']-b['structure_mse'],
            'no_rain_minus_normal_high_r_mse':by['T2_no_rain'][scene]['high_r_mse']-a['high_r_mse'],
            'no_bg_minus_normal_structure_mse':by['T2_no_bg'][scene]['structure_mse']-a['structure_mse'],
            'T2_minus_T1_lpips':a['lpips']-b['lpips']})
    ci=summarize(contrasts);di=summarize(change_scene);sc=summarize(scenes,('condition',));kc=summarize(key_scene,('branch',))
    directional=ci['T2_minus_T1_high_r_mse']['mean']<0 or ci['T2_minus_T1_structure_mse']['mean']<0
    key_directions=kc['rain']['rain_high_frac']['mean']>kc['bg']['rain_high_frac']['mean'] and kc['bg']['structure_high_frac']['mean']>kc['rain']['structure_high_frac']['mean']
    checks={'step0_identity':json.loads((VALID/'preflight/summary.json').read_text())['judgment']=='pass' and (VALID/'gradient_audit/summary.json').exists(),
        'T2_vs_T1_direct_mae_ge_1e-5':di['T1_mae']['mean']>=1e-5,
        'both_branch_interventions_measurable':di['T2_no_bg_mae']['mean']>=1e-8 and di['T2_no_rain_mae']['mean']>=1e-8,
        'prior_interventions_measurable':di['T2_shuffle_mae']['mean']>=1e-8 and di['T2_constant_mae']['mean']>=1e-8,
        'predeclared_region_improves_dense':directional,
        'key_and_branch_region_directions_agree':bool(key_directions and ci['no_rain_minus_normal_high_r_mse']['mean']>0 and ci['no_bg_minus_normal_structure_mse']['mean']>0),
        'T0_locked_lpips_reproduced':abs(sc['T0']['lpips']['mean']-.0099504033)<1e-7,
        'backbone_unchanged':all(json.loads((VALID/c/'summary.json').read_text())['backbone_initial_hash']==json.loads((VALID/c/'summary.json').read_text())['backbone_final_hash'] for c in ['T1','T2','T3','T4','T5'])}
    for name,data in [('per_image.csv',per),('per_scene.csv',scenes),('intervention_per_scene.csv',change_scene),
                      ('scene_contrasts.csv',contrasts),('key_per_image.csv',keys),('key_per_scene.csv',key_scene)]:csv_write(out/name,data)
    summary={'stage':'V4','judgment':'pass' if all(checks.values()) else 'fail','checks':checks,
             'bootstrap':sc,'output_mae_bootstrap':di,'region_contrasts':ci,'final_key_bootstrap':kc,
             'oracle_deployable':False,'sealed_test_used':False,'v5_gate_passed':all(checks.values())}
    write_json(out/'summary.json',summary)
    print(json.dumps({'judgment':summary['judgment'],'checks':checks,'regional':ci,'output_mae':di}),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=VALID/'endpoint');args=ap.parse_args()
    setup();out=args.output;out.mkdir(exist_ok=False)
    write_json(out/'receipt.json',receipt('V4_endpoint'))
    try:run(out)
    except BaseException:
        write_json(out/'failure.json',{'traceback':traceback.format_exc(),'sealed_test_used':False});raise
if __name__=='__main__':main()
