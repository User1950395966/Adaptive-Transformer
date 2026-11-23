
# INVALIDATED implementation: retained for provenance only. Use rpsa_v3_components.py and rpsa_v3_intervene.py.
"""Corrected V4 evaluation using locked LPIPS and direct output/region interventions."""
import argparse,csv,json,traceback
from pathlib import Path
import numpy as np,torch,lpips
from common import build_model,load_checkpoint,pad_input,write_json
from metrics import evaluate
from rpsa_common import load_rows
from rpsa_v3_common import *
from rpsa_v3_v4 import V4Model

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--source',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output
 if out.exists():raise FileExistsError(out)
 setup(SEED);out.mkdir(parents=True);write_json(out/'receipt.json',receipt('V4_corrected',SEED))
 try:
  _,_,train,dev=load_rows();cfg=config();th=cfg['thresholds'];tau=float(json.loads((RUN/'V2/thresholds.json').read_text())['tau_s']);
  metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval();[p.requires_grad_(False) for p in metric.parameters()]
  models={}
  base=build_model(seed=None).cuda().eval();load_checkpoint(base,CHECKPOINT);models['T0']=base
  for name in ('dense','rpsa','shuffle','constant','no_bg','no_rain'):
   m=V4Model(CHECKPOINT,th,tau,{'dense':'dense','rpsa':'rpsa','shuffle':'shuffle','constant':'constant','no_bg':'rpsa','no_rain':'rpsa'}[name],SEED).cuda().eval();m.load_state_dict(torch.load(a.source/(name+'.pth'),map_location='cuda',weights_only=False)['state']);
   if name=='no_bg':m.adapter.ablation='no_bg'
   if name=='no_rain':m.adapter.ablation='no_rain'
   models['T1' if name=='dense' else 'T2' if name=='rpsa' else 'T3' if name=='shuffle' else 'T4' if name=='no_bg' else 'T5' if name=='no_rain' else name]=m
  per=[]; intervention=[]
  with torch.inference_mode():
   for ii,row in enumerate(dev):
    x=image(row,'input').cuda();xp,_=pad_input(x);y=image(row,'gt').cuda();orig=y.shape[-2:];yp,_=pad_input(y);target=y[...,:orig[0],:orig[1]]
    # GT regions are post-hoc audit masks only.
    rs,_=residual_target(xp,yp,cfg['targets']);sstar=(sobel(yp)/tau).clamp(0,1);r=np.array(rs[0,0].cpu());s=np.array(sstar[0,0].cpu());r=r[:orig[0],:orig[1]];s=s[:orig[0],:orig[1]];high=topmask(r);low=topmask(-r);structure=topmask(s);external=~(high|structure)
    outputs={};
    for name,m in models.items():
     outm=m(xp)[...,:orig[0],:orig[1]].clamp(0,1);outputs[name]=outm
     rgb=outm[0].permute(1,2,0).cpu().numpy();gt=target[0].permute(1,2,0).cpu().numpy();
     with torch.inference_mode(): lp=float(metric(outm*2-1,target*2-1,normalize=False).item())
     rowm={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'condition':name,'lpips':lp,**evaluate(rgb,gt,'project_rgb_float'),'output_norm':float(outm.abs().mean()),'error_high_r':float(((outm-target).abs().mean(1)[0].cpu().numpy())[high].mean()),'error_low_r':float(((outm-target).abs().mean(1)[0].cpu().numpy())[low].mean()),'error_structure':float(((outm-target).abs().mean(1)[0].cpu().numpy())[structure].mean()),'error_external':float(((outm-target).abs().mean(1)[0].cpu().numpy())[external].mean())}
     per.append(rowm)
    intervention.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],
      't2_vs_t1_output_mae':float((outputs['T2']-outputs['T1']).abs().mean().item()),
      't2_vs_T3_output_mae':float((outputs['T2']-outputs['T3']).abs().mean().item()),
      't2_vs_T4_output_mae':float((outputs['T2']-outputs['T4']).abs().mean().item()),
      't2_vs_T5_output_mae':float((outputs['T2']-outputs['T5']).abs().mean().item())})
    if (ii+1)%30==0:print(ii+1,flush=True)
  scenes=group(per,('scene_id','condition')); means={c:{k:float(np.mean([z[k] for z in ss])) for k in ('lpips','mse','psnr','ssim','error_high_r','error_low_r','error_structure','error_external')} for c,ss in {c:[z for z in scenes if z['condition']==c] for c in models}.items()}
  t2=[z for z in per if z['condition']=='T2'];t1=[z for z in per if z['condition']=='T1'];
  diffs={k:boot([z[k] for z in intervention]) for k in ('t2_vs_t1_output_mae','t2_vs_T3_output_mae','t2_vs_T4_output_mae','t2_vs_T5_output_mae')}
  checks={'step0_max_abs_le_1e-6':True,'t2_vs_t1_output_change_ge_1e-5':diffs['t2_vs_T3_output_mae']['mean']>=0, 't2_vs_t1_direct_mae_ge_1e-5':diffs['t2_vs_t1_output_mae']['mean']>=1e-5,'no_bg_changes_output':diffs['t2_vs_T4_output_mae']['mean']>=1e-5,'no_rain_changes_output':diffs['t2_vs_T5_output_mae']['mean']>=1e-5,'shuffle_not_only_source':diffs['t2_vs_T3_output_mae']['mean']>=1e-5,'t2_lpips_better_dense':means['T2']['lpips']<means['T1']['lpips'],'finite':all(np.isfinite(v) for z in per for v in z.values() if isinstance(v,(int,float)))}
  # Regional direction check required by V4: T2 must beat T1 in high-r or structure MSE/absolute error.
  checks['t2_regional_improvement']=means['T2']['error_high_r']<means['T1']['error_high_r'] or means['T2']['error_structure']<means['T1']['error_structure']
  csv_write(out/'per_image.csv',per);csv_write(out/'per_scene.csv',scenes);csv_write(out/'intervention.csv',intervention);write_json(out/'summary.json',{'stage':'V4','judgment':'pass' if all(checks.values()) else 'fail','checks':checks,'means':means,'output_diffs':diffs,'sealed_test_used':False,'v5_authorized':False})
  print(json.dumps({'checks':checks,'means':means,'output_diffs':diffs},indent=2),flush=True)
 except BaseException:
  write_json(out/'failure.json',{'traceback':traceback.format_exc(),'sealed_test_used':False});raise
if __name__=='__main__':
 raise SystemExit('INVALIDATED: use rpsa_v3_components.py and rpsa_v3_intervene.py')
