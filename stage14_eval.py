import argparse,json,math
from pathlib import Path
import numpy as np, torch, lpips
from common import ROOT,read_rgb
from stage14_d3ast import make_models
MAN=ROOT/'manifests/rain200l_v1/pairs.jsonl'; DATA=ROOT/'datasets/Rain200L'; RUN=ROOT/'runs/stage14_d3ast_v1_1'
def gauss(k=11,s=1.5,device='cuda'):
 x=torch.arange(k,device=device)-k//2; g=torch.exp(-(x*x)/(2*s*s)); g=g/g.sum(); return g[:,None]*g[None,:]
def ssim(a,b):
 c=a.shape[1]; ker=gauss(device=a.device).expand(c,1,11,11); mu1=torch.conv2d(a,ker,padding=5,groups=c);mu2=torch.conv2d(b,ker,padding=5,groups=c); s1=torch.conv2d(a*a,ker,padding=5,groups=c)-mu1*mu1;s2=torch.conv2d(b*b,ker,padding=5,groups=c)-mu2*mu2;co=torch.conv2d(a*b,ker,padding=5,groups=c)-mu1*mu2; C1=.01**2;C2=.03**2; out=((2*mu1*mu2+C1)*(2*co+C2))/((mu1*mu1+mu2*mu2+C1)*(s1+s2+C2)); return float(out[...,5:-5,5:-5].mean())
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,default=RUN);ap.add_argument('--conditions',nargs='+',default=['M_L1','M0','M1','M2','M3']);ap.add_argument('--seed',type=int,default=100);a=ap.parse_args();
 rows=[json.loads(x) for x in MAN.read_text().splitlines() if '"project_split": "dev"' in x]; assert len(rows)==180
 device=torch.device('cuda'); net=lpips.LPIPS(net='alex',version='0.1').to(device).eval(); [p.requires_grad_(False) for p in net.parameters()]
 out={}
 for kind in a.conditions:
  model=make_models(a.seed)[kind].to(device).eval(); weights=a.root/f'14A_{kind}_seed{a.seed}/final.pth'; st=torch.load(weights,map_location='cpu',weights_only=False); model.load_state_dict(st['model'],strict=True); vals=[]
  for i,r in enumerate(rows,1):
   x=read_rgb(DATA/r['input_path']).astype(np.float32)/255.;gt=read_rgb(DATA/r['gt_path']).astype(np.float32)/255.; xt=torch.from_numpy(x).permute(2,0,1)[None].to(device); g=torch.from_numpy(gt).permute(2,0,1)[None].to(device)
   with torch.no_grad(): y=model(xt).clamp(0,1); mse=float((y-g).pow(2).mean()); p=float(net(y*2-1,g*2-1).mean()); ss=ssim(y,g); vals.append({'sample_id':r['sample_id'],'scene_id':r['scene_id'],'mse':mse,'psnr':10*math.log10(1/max(mse,1e-15)),'ssim':ss,'lpips':p})
   if i%30==0: print(kind,i,flush=True)
  out[kind]=vals; del model; torch.cuda.empty_cache()
 (a.root/'stage14_main_metrics.json').write_text(json.dumps({'seed':a.seed,'conditions':a.conditions,'metrics':out,'sealed_test_pixels_read':0},indent=2)); print('done')
if __name__=='__main__':main()
