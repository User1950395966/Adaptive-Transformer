"""R2 deterministic closure/constant/shift/block-shuffle interventions."""
import argparse,csv,json
import numpy as np, torch
from common import ROOT,predict,read_rgb,sha256,write_json
from drd_sparse_model import make_model
from metrics import evaluate

def boot(x,seed=20261117,n=10000):
 x=np.asarray(x,float);r=np.random.default_rng(seed);d=x[r.integers(0,len(x),(n,len(x)))].mean(1);return {'mean':float(x.mean()),'lo95':float(np.quantile(d,.025)),'hi95':float(np.quantile(d,.975)),'n':n,'seed':seed}

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=str,required=True);p.add_argument('--output',type=str,required=True);args=p.parse_args(); outp=__import__('pathlib').Path(args.output)
 if outp.exists():raise FileExistsError(outp)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2)
 rows=[json.loads(x) for x in (ROOT/'manifests/rain200l_v1/pairs.jsonl').read_text().splitlines() if json.loads(x)['project_split']=='dev'];rows=sorted(rows,key=lambda r:int(r['sample_id'].split('/')[1]));sel=[];seen=set()
 for r in rows:
  if r['scene_id'] not in seen:sel.append(r);seen.add(r['scene_id'])
 model=make_model('/root/autodl-tmp/adaptive_transformer/runs/m3_baseline_rain200l_v2_seed100/best.pth',mode='d').cuda().eval();state=torch.load(args.checkpoint,map_location='cuda',weights_only=False);model.load_state_dict(state['params'],strict=True);attn=model.decoder_level2[0].attn;outp.mkdir(parents=True)
 rec=[]
 with torch.inference_mode():
  for r in sel:
   a=read_rgb(ROOT/'datasets/Rain200L'/r['input_path']);gt=read_rgb(ROOT/'datasets/Rain200L'/r['gt_path']).astype(np.float32)/255
   attn.mode='d';attn.disable_component=False;normal,_=predict(model,a)
   variants={}
   attn.disable_component=True;variants['off']=predict(model,a)[0]
   attn.disable_component=False
   for name,mode in [('const','const'),('shift','shift'),('shuffle','shuffle')]:attn.mode=mode;variants[name]=predict(model,a)[0]
   attn.mode='d';
   row={'sample_id':r['sample_id'],'scene_id':r['scene_id']}
   for name,y in [('normal',normal),*variants.items()]: row[f'{name}_psnr']=evaluate(y.astype(np.float32),gt,'project_rgb_float')['psnr'];row[f'{name}_mse']=evaluate(y.astype(np.float32),gt,'project_rgb_float')['mse']
   for name,y in variants.items():row[f'delta_{name}']=float(np.mean(np.abs(y-normal)))
   rec.append(row)
 with (outp/'per_image.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rec[0]));w.writeheader();w.writerows(rec)
 keys=['delta_off','delta_const','delta_shift','delta_shuffle'];summary={'status':'complete','images':30,'clean_scenes':30,'sealed_test_used':False,'mean':{k:float(np.mean([r[k] for r in rec])) for k in keys},'scene_bootstrap':{k:boot([r[k] for r in rec]) for k in keys},'metric_means':{k:float(np.mean([r[k] for r in rec])) for k in ('normal_psnr','off_psnr','const_psnr','shift_psnr','shuffle_psnr','normal_mse','off_mse','const_mse','shift_mse','shuffle_mse')}}
 write_json(outp/'summary.json',summary);print(summary,flush=True)

if __name__=='__main__':main()
