"""Evaluate frozen-component R2 checkpoints on the fixed 30-scene panel."""
import argparse,csv,json
from pathlib import Path
import numpy as np, torch, lpips
from common import ROOT, predict, read_rgb, sha256, write_json, build_model, load_checkpoint
from drd_sparse_model import make_model
from metrics import evaluate

def boot(x,seed=20261117,n=10000):
    x=np.asarray(x,float); r=np.random.default_rng(seed); d=x[r.integers(0,len(x),(n,len(x)))].mean(1)
    return {'mean':float(x.mean()),'lo95':float(np.quantile(d,.025)),'hi95':float(np.quantile(d,.975)),'n':n,'seed':seed}

def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--mode',choices=['base','zero','d','shuffle','const'],required=True);p.add_argument('--disable-sparse',action='store_true');p.add_argument('--r0',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--all-dev',action='store_true');args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2)
    manifest=ROOT/'manifests/rain200l_v1/pairs.jsonl'; rows=[json.loads(x) for x in manifest.read_text().splitlines() if json.loads(x)['project_split']=='dev']; rows=sorted(rows,key=lambda r:int(r['sample_id'].split('/')[1])); selected=[]; seen=set()
    for r in rows:
        if args.all_dev or r['scene_id'] not in seen: selected.append(r);seen.add(r['scene_id'])
    state=torch.load(args.checkpoint,map_location='cuda',weights_only=False)
    if args.mode=='base': model=build_model(); model.load_state_dict(state['params'],strict=True)
    else:
        model=make_model('/root/autodl-tmp/adaptive_transformer/runs/m3_baseline_rain200l_v2_seed100/best.pth',mode=args.mode,disable_sparse=args.disable_sparse); model.load_state_dict(state['params'],strict=True)
    model=model.cuda(); model.eval()
    metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval(); [q.requires_grad_(False) for q in metric.parameters()]
    args.output.mkdir(parents=True)
    out=[]
    with torch.inference_mode():
        for r in selected:
            a=read_rgb(ROOT/'datasets/Rain200L'/r['input_path']); b=read_rgb(ROOT/'datasets/Rain200L'/r['gt_path']); target=b.astype(np.float32)/255; y,_=predict(model,a); y=np.clip(y,0,1).astype(np.float32)
            x=torch.from_numpy(y).permute(2,0,1).unsqueeze(0).cuda(); z=torch.from_numpy(target).permute(2,0,1).unsqueeze(0).cuda(); lp=float(metric(x,z,normalize=True).item()); m=evaluate(y,target,'project_rgb_float')
            out.append({'sample_id':r['sample_id'],'scene_id':r['scene_id'],'lpips_alex':lp,**m})
    means={k:float(np.mean([r[k] for r in out])) for k in ('lpips_alex','mse','psnr','ssim')}
    scenes={s:{k:float(np.mean([r[k] for r in out if r['scene_id']==s])) for k in means} for s in sorted(seen)}
    with (args.output/'per_image.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
    write_json(args.output/'summary.json',{'status':'complete','mode':args.mode,'disable_sparse':args.disable_sparse,'images':len(selected),'clean_scenes':len(scenes),'sealed_test_used':False,'mean_per_image':means,'scene_bootstrap':{k:boot([v[k] for v in scenes.values()]) for k in means},'per_scene':scenes})
    print(means,flush=True)

if __name__=='__main__': main()
