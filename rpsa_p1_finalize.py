"""Complete P1 map-level cross-rain and calibration audit from a trained predictor."""
import argparse,csv,json,random
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
from scipy.stats import spearmanr
from common import ROOT,build_model,load_checkpoint,read_rgb,pad_input,sha256,write_json
from rpsa_model import PriorPredictor,prior_maps,state_hash
from rpsa_common import load_rows,residual_targets

def rho(a,b):
 x=spearmanr(np.asarray(a).ravel(),np.asarray(b).ravel()).statistic;return float(x) if np.isfinite(x) else 0.
def hit(a,b):
 k=max(1,int(.2*a.size));return float(np.intersect1d(np.argpartition(a.ravel(),-k)[-k:],np.argpartition(b.ravel(),-k)[-k:]).size/k)
def shuffle(a):
 h,w=a.shape;ph=(-h)%8;pw=(-w)%8;z=np.pad(a,((0,ph),(0,pw)),mode='reflect');nh,nw=z.shape[0]//8,z.shape[1]//8;blk=z.reshape(nh,8,nw,8).transpose(0,2,1,3).reshape(-1,8,8);blk=blk[np.random.default_rng(20261119).permutation(len(blk))];return blk.reshape(nh,nw,8,8).transpose(0,2,1,3).reshape(*z.shape)[:h,:w]
def boot(x,n=10000):
 x=np.asarray(x,float);r=np.random.default_rng(20261119);d=x[r.integers(0,len(x),(n,len(x)))].mean(1);return {'mean':float(x.mean()),'lo95':float(np.quantile(d,.025)),'hi95':float(np.quantile(d,.975)),'n':n,'seed':20261119}

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--predictor',type=Path,required=True);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();
 if args.output.exists():raise FileExistsError(args.output)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);manifest,rows,train,dev=load_rows();cfg=json.loads(args.config.read_text());thresholds=cfg['thresholds'];targets=cfg['targets'];model=build_model(seed=None).cuda().eval();load_checkpoint(model,args.checkpoint);pred=PriorPredictor(96).cuda().eval();pred.load_state_dict(torch.load(args.predictor,map_location='cuda',weights_only=False)['params']);feat={};handle=model.decoder_level2[0].attn.register_forward_pre_hook(lambda m,i:feat.update(x=i[0].detach())); maps={};per=[]
 with torch.no_grad():
  for row in dev:
   a=read_rgb(ROOT/'datasets/Rain200L'/row['input_path']);g=read_rgb(ROOT/'datasets/Rain200L'/row['gt_path']).astype(np.float32)/255;x=torch.from_numpy(a.astype(np.float32)/255).permute(2,0,1).unsqueeze(0).cuda();y=torch.from_numpy(g).permute(2,0,1).unsqueeze(0).cuda();xp=pad_input(x)[0];yp=pad_input(y)[0];feat.clear();model(xp);f=feat['x'];phi=prior_maps(xp,thresholds);r,u=pred(f,*phi);rs,us=residual_targets(xp,yp,targets);r=F.interpolate(r,size=rs.shape[-2:],mode='bilinear',align_corners=False);rs=rs;pm=r.cpu().numpy()[0,0];tm=rs.cpu().numpy()[0,0];hpm=F.interpolate(phi[0],size=rs.shape[-2:],mode='bilinear',align_corners=False).cpu().numpy()[0,0];ccm=F.interpolate(phi[1],size=rs.shape[-2:],mode='bilinear',align_corners=False).cpu().numpy()[0,0];maps.setdefault(row['scene_id'],[]).append(pm);per.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'rho_r':rho(pm,tm),'rho_shuffle':rho(shuffle(pm),tm),'hit_r':hit(pm,tm),'hit_const':.2,'rho_hp':rho(pm,hpm),'rho_cc':rho(pm,ccm),'r_mae':float(np.mean(abs(pm-tm)))})
 handle.remove();scene=[];cross=[]
 for s,arr in maps.items():
  z=[r for r in per if r['scene_id']==s];pairs=[rho(arr[i],arr[j]) for i in range(len(arr)) for j in range(i+1,len(arr))];cross.extend(pairs);scene.append({'scene_id':s,'rho_r':float(np.mean([r['rho_r'] for r in z])),'rho_shuffle':float(np.mean([r['rho_shuffle'] for r in z])),'hit_r':float(np.mean([r['hit_r'] for r in z])),'hit_const':.2,'cross_rain_spearman':float(np.mean(pairs)),'rho_hp':float(np.mean([r['rho_hp'] for r in z])),'rho_cc':float(np.mean([r['rho_cc'] for r in z])),'r_mae':float(np.mean([r['r_mae'] for r in z]))})
 means={k:float(np.mean([r[k] for r in scene])) for k in ('rho_r','rho_shuffle','hit_r','hit_const','cross_rain_spearman','rho_hp','rho_cc','r_mae')};summary={'status':'complete','images':180,'clean_scenes':30,'sealed_test_used':False,'means':means,'bootstrap':{k:boot([r[k] for r in scene]) for k in means},'pass':means['cross_rain_spearman']>=.40 and means['hit_r']-means['hit_const']>=.05 and means['rho_r']-means['rho_shuffle']>=.10,'per_scene':scene}
 args.output.mkdir(parents=True);write_json(args.output/'summary.json',summary)
 with (args.output/'per_image.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
 print(summary,flush=True)
if __name__=='__main__':main()
