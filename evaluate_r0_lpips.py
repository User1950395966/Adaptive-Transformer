"""R0: frozen 30-scene Rain200L development evaluation with LPIPS-AlexNet."""
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
import lpips

from common import ROOT, build_model, load_checkpoint, predict, read_rgb, sha256, to_uint8, write_json
from metrics import evaluate

def manual_lpips(net, a, b):
    """Independent spelling of LPIPS v0.1 forward using frozen submodules."""
    a = net.scaling_layer(a); b = net.scaling_layer(b)
    oa, ob = net.net.forward(a), net.net.forward(b)
    value = 0.0
    for i, (xa, xb) in enumerate(zip(oa, ob)):
        na = xa / torch.sqrt(torch.sum(xa * xa, dim=1, keepdim=True) + 1e-10)
        nb = xb / torch.sqrt(torch.sum(xb * xb, dim=1, keepdim=True) + 1e-10)
        diff = (na - nb) ** 2
        value = value + torch.mean(net.lins[i].model[1](diff), dim=(2, 3), keepdim=True)
    return value

def bootstrap(scene_scores, seed=20261117, n=10000):
    rng = np.random.default_rng(seed)
    x = np.asarray(scene_scores, dtype=np.float64)
    draws = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return {'n': n, 'seed': seed, 'mean': float(x.mean()), 'lo95': float(np.quantile(draws,.025)), 'hi95': float(np.quantile(draws,.975))}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--weights',type=Path,required=True); p.add_argument('--output',type=Path,required=True); args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    manifest=ROOT/'manifests/rain200l_v1/pairs.jsonl'; rows=[json.loads(x) for x in manifest.read_text().splitlines() if json.loads(x)['project_split']=='dev']
    if len(rows)!=180 or len({r['scene_id'] for r in rows})!=30: raise ValueError('dev contract failed')
    model=build_model().cuda(); ck=load_checkpoint(model,args.weights); model.eval()
    metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval()
    for q in metric.parameters(): q.requires_grad_(False)
    args.output.mkdir(parents=True); pred_dir=args.output/'predictions'; pred_dir.mkdir()
    write_json(args.output/'metric_audit_regression.json', {})
    # Deterministic regression on three tensors, including the independent manual implementation.
    g=torch.Generator(device='cuda').manual_seed(20261117)
    ra=torch.rand((1,3,96,128),generator=g,device='cuda'); rb=torch.rand((1,3,96,128),generator=g,device='cuda')
    with torch.inference_mode():
        module=float(metric(ra,rb,normalize=True).item()); manual=float(manual_lpips(metric,2*ra-1,2*rb-1).item())
        repeat=float(metric(ra,rb,normalize=True).item())
    regression={'module':module,'manual':manual,'abs_diff':abs(module-manual),'repeat_abs_diff':abs(module-repeat),'pass':abs(module-manual)<1e-6 and module==repeat}
    if not regression['pass']: raise RuntimeError(regression)
    write_json(args.output/'metric_audit_regression.json',regression)
    scores=[]
    with (args.output/'per_image.csv').open('w') as f:
        writer=None
        for i,row in enumerate(rows):
            root=ROOT/'datasets/Rain200L'; a=read_rgb(root/row['input_path']); b=read_rgb(root/row['gt_path'])
            for k in ('input','gt'):
                path=root/row[k+'_path']
                if sha256(path)!=row[k]['sha256']: raise ValueError('dataset hash changed')
            out,_=predict(model,a); out=np.clip(out,0,1).astype(np.float32); target=b.astype(np.float32)/255
            with torch.inference_mode():
                x=torch.from_numpy(out).permute(2,0,1).unsqueeze(0).cuda(); y=torch.from_numpy(target).permute(2,0,1).unsqueeze(0).cuda()
                lp=float(metric(x,y,normalize=True).item())
            png=pred_dir/(row['sample_id'].replace('/','_')+'.png'); from PIL import Image; Image.fromarray(to_uint8(out)).save(png)
            rgb=evaluate(out,target,'project_rgb_float'); y8=evaluate(to_uint8(out),b,'official_y8')
            scores.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'input_sha256':sha256(root/row['input_path']),'gt_sha256':sha256(root/row['gt_path']),'prediction_sha256':sha256(png),'lpips_alex':lp,'rgb_mse':rgb['mse'],'rgb_psnr':rgb['psnr'],'rgb_ssim':rgb['ssim'],'y8_psnr':y8['psnr'],'y8_ssim':y8['ssim']})
            if writer is None: writer=csv.DictWriter(f,fieldnames=list(scores[-1])); writer.writeheader()
            writer.writerow(scores[-1]); f.flush()
            if (i+1)%30==0: print('R0',i+1,flush=True)
    scenes={s:{k:float(np.mean([r[k] for r in scores if r['scene_id']==s])) for k in ('lpips_alex','rgb_mse','rgb_psnr','rgb_ssim','y8_psnr','y8_ssim')} for s in sorted({r['scene_id'] for r in scores})}
    summary={'status':'complete','images':len(scores),'clean_scenes':len(scenes),'sealed_test_used':False,'checkpoint':ck,'manifest_sha256':sha256(manifest),'metric_audit_regression':regression,'mean_per_image':{k:float(np.mean([r[k] for r in scores])) for k in scenes[next(iter(scenes))]},'scene_bootstrap':{k:bootstrap([v[k] for v in scenes.values()]) for k in ('lpips_alex','rgb_mse','rgb_psnr','rgb_ssim','y8_psnr','y8_ssim')},'per_scene':scenes}
    write_json(args.output/'summary.json',summary)
    print(json.dumps(summary['mean_per_image'],indent=2),flush=True)

if __name__=='__main__': main()
