import json,csv,time
from pathlib import Path
import numpy as np,torch
from common import ROOT,build_model,load_checkpoint,read_rgb,pad_input,sha256
from feasibility_train import install_gate
from metrics import evaluate
RUNS=ROOT/'runs';OUT=ROOT/'analysis/feasibility_best_compare_20261109';OUT.mkdir(exist_ok=True)
manifest=ROOT/'manifests/rain200l_v1/pairs.jsonl';rows=list(map(json.loads,manifest.read_text().splitlines())); reps={}
for r in sorted(rows,key=lambda x:int(x['sample_id'].split('/')[1])):
 if r['project_split']=='dev':reps.setdefault(r['scene_id'],r)
rows=list(reps.values());assert len(rows)==30
runs={'t1_s100':RUNS/'feasibility_t1_3000_20261107/best.pth','t2_s100':RUNS/'feasibility_t2_3000_20261108/best.pth','t1_s101':RUNS/'feasibility_t1_3000_seed101_20261108/best.pth','t2_s101':RUNS/'feasibility_t2_3000_seed101_20261109/best.pth'}
all={}
for name,weight in runs.items():
 model=build_model().eval();
 if name.startswith('t1') or name.startswith('t2'): install_gate(model, supervise=name.startswith('t2'))
 model=model.cuda().eval();load_checkpoint(model,weight); scores=[];start=time.perf_counter()
 with torch.inference_mode():
  for r in rows:
   root=ROOT/'datasets/Rain200L';a=read_rgb(root/r['input_path']);b=read_rgb(root/r['gt_path']).astype(np.float32)/255
   x=torch.from_numpy(a.astype(np.float32)/255).permute(2,0,1).unsqueeze(0).cuda();x,_=pad_input(x);y=model(x)[...,:a.shape[0],:a.shape[1]].clamp(0,1)[0].permute(1,2,0).cpu().numpy();s=evaluate(y,b,'project_rgb_float');scores.append({'scene_id':r['scene_id'],'sample_id':r['sample_id'],'psnr':s['psnr'],'mse':s['mse']})
 all[name]=scores;print(name,np.mean([x['psnr'] for x in scores]),'seconds',time.perf_counter()-start)
with (OUT/'scores.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=['name','scene_id','sample_id','psnr','mse']);w.writeheader()
 for n,ss in all.items():
  for s in ss:w.writerow({'name':n,**s})
for a,b in [('t1_s100','t2_s100'),('t1_s101','t2_s101')]:
 d=np.array([y['psnr']-x['psnr'] for x,y in zip(all[a],all[b])]);print(a,b,'delta',d.mean(),'median',np.median(d),'positive',int((d>0).sum()),'std',d.std())
json.dump({'runs':{k:str(v) for k,v in runs.items()},'results':{k:{'mean_psnr':float(np.mean([x['psnr'] for x in v])),'mean_mse':float(np.mean([x['mse'] for x in v]))} for k,v in all.items()}},open(OUT/'summary.json','w'),indent=2)
