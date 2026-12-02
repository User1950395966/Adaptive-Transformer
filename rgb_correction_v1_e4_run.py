"""Execute E4-0, stabilization A, and conditional stable-parent B."""
import csv, json, math, shutil, traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from rgb_correction_v1_e4_core import *
from rgb_correction_v1_e4_zero import main as preflight
from rgb_correction_v1_e4_train import train_one
from rgb_correction_v1_e0 import metric_model
from rgb_correction_v1_e4_eval import evaluate_checkpoint
from rgb_correction_v1_e4_fastcache import install as install_fastcache

OBS=[2500,3000,3500,4000,4500,5000]

def rows_csv(path):
    out=[]
    for r in csv.DictReader(Path(path).open()):
        z={}
        for k,v in r.items():
            try:z[k]=float(v)
            except (TypeError,ValueError):z[k]=v
        out.append(z)
    return out

def scene_values(path):
    rr=rows_csv(path); assert len(rr)==30
    return {r['scene_id']:r for r in rr}

def bootstrap(a,b,metric,relative=False,n=10000,seed=20261202):
    keys=sorted(a); x=np.asarray([a[k][metric] for k in keys]); y=np.asarray([b[k][metric] for k in keys])
    ids=np.random.default_rng(seed).integers(0,len(keys),(n,len(keys)))
    d=x[ids].mean(1)/y[ids].mean(1)-1 if relative else (x-y)[ids].mean(1)
    return {'point':float(x.mean()/y.mean()-1 if relative else (x-y).mean()),'q05':float(np.quantile(d,.05)),'q95':float(np.quantile(d,.95)),'q99':float(np.quantile(d,.99)),'mu':float(x.mean()),'ref_mu':float(y.mean()),'n':len(keys),'resamples':n}

def guard(v):
    return bool(v['lpips']['point']<=-.005 and v['psnr']['point']>=-.05 and v['ssim']['point']>=-.0005 and v['mse']['point']<=.01)

def eval_summary(seed,step):
    folder=E4/'E4_0'/'reproduction'/str(seed) if step==2000 else E4/'evaluation'/'E4_A'/'0'/str(seed)/str(step)
    p=folder/'whole_per_scene.csv'
    t0=scene_values(OLD/'evaluation'/'T0'/'whole_per_scene.csv'); cur=scene_values(p)
    metrics={m:bootstrap(cur,t0,m,m in ['lpips','mse']) for m in ['lpips','psnr','ssim','mse']}
    return {'seed':seed,'step':step,'path':str(p),'metrics':metrics,'guard_pass':guard(metrics)}

def decide_A():
    per={str(s):[eval_summary(s,t) for t in [2000,*OBS]] for s in SEEDS}
    # Stability is based on unrounded point means and strict relative thresholds.
    stable={}
    for s in SEEDS:
        by={z['step']:z for z in per[str(s)]}; chosen=None; intervals=[]
        for t in OBS:
            if t<3500: continue
            pts=[by[t-1000],by[t-500],by[t]]
            okguards=all(z['guard_pass'] for z in pts)
            changes=[]
            for a,b in zip(pts[:-1],pts[1:]):
                ch={m:abs(b['metrics'][m]['mu']/a['metrics'][m]['mu']-1) for m in ['psnr','ssim','mse']}
                changes.append({'from':a['step'],'to':b['step'],**ch,'stable':all(v<.0005 for v in ch.values())})
            # preceding interval is t-1500 -> t-1000.
            a=by[t-1500]; b=by[t-1000]
            ch={m:abs(b['metrics'][m]['mu']/a['metrics'][m]['mu']-1) for m in ['psnr','ssim','mse']}
            changes.insert(0,{'from':a['step'],'to':b['step'],**ch,'stable':all(v<.0005 for v in ch.values())})
            intervals.extend(changes)
            if okguards and all(z['stable'] for z in changes): chosen=t;break
        stable[str(s)]=chosen
    all_stable=all(v is not None for v in stable.values())
    status='stable_parents_ready' if all_stable else 'base_not_stable_by_max'
    decision={'stage':'E4_A','status':status,'stable_steps':stable,'observations':per,'stable_rule_threshold':.0005,'quality_guard':'T0 point guard plus LPIPS one-sided q95<0','E4_B_allowed':all_stable,'sealed_test_used':False}
    write_json(E4/'E4_A'/'decision.json',decision)
    e4state('E4-A判定',f'- 三个seed稳定step={stable}；状态={status}。'+(' 全部达到稳定规则，进入E4-B。' if all_stable else ' 未全部达到稳定规则，依协议停止，不执行E4-B。'))
    return decision

def b_metrics(seed,label,stable_step):
    p=E4/'evaluation'/'E4_B'/label/str(seed)/'whole_per_scene.csv'
    z=scene_values(p);zero=scene_values(E4/'evaluation'/'E4_B'/'0'/str(seed)/'whole_per_scene.csv')
    t0=scene_values(OLD/'evaluation'/'T0'/'whole_per_scene.csv')
    return {'seed':seed,'condition':label,'start_step':stable_step,'end_step':stable_step+500,'vs_0':{m:bootstrap(z,zero,m,m in ['lpips','mse']) for m in ['lpips','psnr','ssim','mse']},'vs_T0':{m:bootstrap(z,t0,m,m in ['lpips','mse']) for m in ['lpips','psnr','ssim','mse']}}

def decide_B(stable):
    report={}
    for label in ['R','S','RS']:
        report[label]=[b_metrics(s,label,stable[str(s)]) for s in SEEDS]
    elig={}
    for label,rr in report.items():
        per=[]
        for z in rr:
            v=z['vs_0']; gain=-v['lpips']['point']; q99=v['lpips']['q99']
            pix0=(v['psnr']['point']>=-.05 and v['ssim']['point']>=-.0005 and v['mse']['point']<=.01)
            pixT=(z['vs_T0']['psnr']['point']>=-.05 and z['vs_T0']['ssim']['point']>=-.0005 and z['vs_T0']['mse']['point']<=.01)
            per.append({'seed':z['seed'],'gain':gain,'threshold_mu':.9975*v['lpips']['ref_mu'],'point_pass':v['lpips']['mu']<=.9975*v['lpips']['ref_mu'],'q99':q99,'q99_pass':q99<0,'pixel_vs_0_pass':pix0,'pixel_vs_T0_pass':pixT,'eligible':bool(gain>=.0025 and q99<0 and pix0 and pixT)})
        elig[label]=all(z['eligible'] for z in per); report[label+'_eligibility']=per
    d={'stage':'E4_B','status':'eligible_candidate' if any(elig.values()) else 'no_eligible_candidate','eligible':elig,'metrics':report,'E4_C_allowed':any(elig.values()),'sealed_test_used':False}
    write_json(E4/'E4_B'/'decision.json',d);e4state('E4-B判定',f'- R/S/RS三项候选逐seed复验完成；eligible={elig}，状态={d["status"]}。'+(' E4-C需单独条件授权。' if any(elig.values()) else ' 依协议停止，不执行E4-C。'))
    return d

def main():
    if (E4/'E4_A'/'decision.json').exists() or list((E4/'E4_A').glob('0/*/initial.pth')) or (E4/'invalidated').exists():
        raise SystemExit('Existing E4 training evidence: use the read-only audit; do not restart training.')

    setup(20261202); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    if not E4.exists(): init_e4()
    if not (E4/"E4_0"/"summary.json").exists(): preflight()
    tr,dv=rows(); cache=E4Cache(tr,dv,load_cal()); install_fastcache(cache); metric=metric_model()
    for i,row in enumerate(tr+dv):
        cache.get(row)
        if (i+1)%100==0: print("E4 cache warm",i+1,"/",len(tr+dv),flush=True)
    cache.flush()
    for seed in SEEDS:
        train_one(cache,seed,'0',['zero','zero'],metric,'E4_A',start_step=2000,end_step=5000,observe=OBS,eval_cache=cache)
    decision=decide_A()
    if not decision['E4_B_allowed']:
        write_json(E4/'E4_B'/'status.json',{'status':'not_executed','reason':'all_three_seeds_not_stable','optimizer_updates':0})
        return
    tr,dv=rows(); cache=E4Cache(tr,dv,load_cal()); install_fastcache(cache); metric=metric_model(); stable=decision['stable_steps']
    for seed in SEEDS:
        parent=E4/'E4_A'/'0'/str(seed)/f'checkpoint_{stable[str(seed)]}.pth'
        for label,route in A_CONDITIONS.items():
            train_one(cache,seed,label,route,metric,'E4_B',start_step=stable[str(seed)],end_step=stable[str(seed)]+500,parent_override=parent)
            evaluate_checkpoint(cache,seed,label,route,metric,E4/'E4_B'/label/str(seed)/'final.pth',E4/'evaluation'/'E4_B'/label/str(seed),controls=label!='0')
    decide_B(stable)
    write_json(E4/'summary.json',{'status':'complete_computation_pending_review','E4_A_updates':sum(5000-2000 for _ in SEEDS),'E4_B_updates':6000,'sealed_test_used':False})

if __name__=='__main__':
    try:main()
    except BaseException:
        write_json(E4/('failure_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json'),{'traceback':traceback.format_exc()})
        raise
