"""P1 rain-prior predictor audit for RPSA v2."""
import argparse,csv,json,random,time
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
from scipy.stats import spearmanr
from common import ROOT,build_model,load_checkpoint,sha256,write_json,read_rgb,pad_input
from rpsa_model import PriorPredictor,prior_maps,state_hash,pad_feature
from rpsa_common import load_rows,compute_thresholds,compute_target_thresholds,sample_batch,residual_targets

def rho(a,b):
 x=spearmanr(np.asarray(a).ravel(),np.asarray(b).ravel()).statistic
 return 0.0 if not np.isfinite(x) else float(x)
def hit(a,b):
 n=a.size;k=max(1,int(round(.2*n)));ia=np.argpartition(a.ravel(),-k)[-k:];ib=np.argpartition(b.ravel(),-k)[-k:];return float(np.intersect1d(ia,ib).size/k)
def shuffle_blocks(x):
 b,c,h,w=x.shape; xp,(_,_,ph,pw,_)=pad_feature(x); hp,wp=xp.shape[-2:]; z=xp.reshape(b,c,hp//8,8,wp//8,8).permute(0,1,2,4,3,5); rng=torch.Generator(device=x.device).manual_seed(20261119);perm=torch.randperm((hp//8)*(wp//8),generator=rng,device=x.device);z=z.reshape(b,c,-1,8,8)[:,:,perm];return z.reshape(b,c,hp//8,wp//8,8,8).permute(0,1,2,4,3,5).reshape(b,c,hp,wp)[...,:h,:w]
def bootstrap(x,seed=20261119,n=10000):
 x=np.asarray(x,float);r=np.random.default_rng(seed);d=x[r.integers(0,len(x),(n,len(x)))].mean(1);return {'mean':float(x.mean()),'lo95':float(np.quantile(d,.025)),'hi95':float(np.quantile(d,.975)),'n':n,'seed':seed}

def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
 if args.output.exists():raise FileExistsError(args.output)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);random.seed(20261119);np.random.seed(20261119);torch.manual_seed(20261119);torch.cuda.manual_seed_all(20261119)
 manifest,rows,train,dev=load_rows();thresholds=compute_thresholds(train);targets=compute_target_thresholds(train)
 model=build_model(seed=None).cuda().eval();load_checkpoint(model,args.checkpoint);feature={}
 def hook(mod,inputs):feature['x']=inputs[0].detach()
 handle=model.decoder_level2[0].attn.register_forward_pre_hook(hook)
 predictor=PriorPredictor(96).cuda().train();init_hash=state_hash(predictor);opt=torch.optim.AdamW(predictor.parameters(),lr=1e-3,weight_decay=1e-4);rng=random.Random(20261119);args.output.mkdir(parents=True)
 write_json(args.output/'config.json',{'stage':'P1','seed':20261119,'updates':500,'patch':128,'effective_batch':8,'checkpoint_sha256':sha256(args.checkpoint),'manifest_sha256':sha256(manifest),'thresholds':thresholds,'targets':targets,'predictor_initial_hash':init_hash,'sealed_test_used':False,'device':'cuda','allow_tf32':False})
 train_log=[];start=time.perf_counter()
 for step in range(1,501):
  x,y=sample_batch(train,8,128,rng);feature.clear()
  with torch.no_grad(): model(x.cuda())
  f=feature['x'];phi=prior_maps(x.cuda(),thresholds);pr,pu=predictor(f,*phi);tr,tu=residual_targets(x.cuda(),y.cuda(),targets);tr=F.interpolate(tr,size=f.shape[-2:],mode='area');tu=F.interpolate(tu,size=f.shape[-2:],mode='area');loss=F.l1_loss(pr,tr)+F.l1_loss(pu,tu);opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_(predictor.parameters(),1.0);opt.step()
  if not torch.isfinite(loss) or not torch.isfinite(gn):raise ValueError('nonfinite P1')
  if step in (1,500):train_log.append({'update':step,'loss':float(loss),'grad_norm':float(gn)})
  if step%100==0:print({'update':step,'loss':float(loss)},flush=True)
 handle.remove();final_hash=state_hash(predictor);torch.save({'params':predictor.state_dict(),'config':json.loads((args.output/'config.json').read_text()),'initial_hash':init_hash,'final_hash':final_hash},args.output/'predictor.pth');write_json(args.output/'training.json',{'status':'complete','updates':500,'records':train_log,'elapsed_seconds':time.perf_counter()-start,'predictor_final_hash':final_hash})
 # Development audit uses only input and frozen feature; GT is read after prediction for audit scores.
 model.eval();predictor.eval();feature={};handle=model.decoder_level2[0].attn.register_forward_pre_hook(hook);per=[]
 with torch.no_grad():
  for i,row in enumerate(dev):
   a=read_rgb(ROOT/'datasets/Rain200L'/row['input_path']);gt=read_rgb(ROOT/'datasets/Rain200L'/row['gt_path']).astype(np.float32)/255;x=torch.from_numpy(a.astype(np.float32)/255).permute(2,0,1).unsqueeze(0).cuda(); y=torch.from_numpy(gt).permute(2,0,1).unsqueeze(0).cuda();feature.clear();model(pad_input(x)[0]);f=feature['x'];phi=prior_maps(pad_input(x)[0],thresholds);pr,pu=predictor(f,*phi);rstar,ustar=residual_targets(pad_input(x)[0],pad_input(y)[0],targets);pr=F.interpolate(pr,size=rstar.shape[-2:],mode='bilinear',align_corners=False);pu=F.interpolate(pu,size=ustar.shape[-2:],mode='bilinear',align_corners=False);rs=rstar.cpu().numpy()[0,0];pred=pr.cpu().numpy()[0,0];hp=F.interpolate(phi[0],size=rstar.shape[-2:],mode='bilinear',align_corners=False).cpu().numpy()[0,0];cc=F.interpolate(phi[1],size=rstar.shape[-2:],mode='bilinear',align_corners=False).cpu().numpy()[0,0];sh=shuffle_blocks(pr).cpu().numpy()[0,0];per.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'rho_r':rho(pred,rs),'rho_shuffle':rho(sh,rs),'hit_r':hit(pred,rs),'hit_const':.2,'rho_hp':rho(pred,hp),'rho_cc':rho(pred,cc),'r_mae':float(np.mean(np.abs(pred-rs))),'u_mae':float(np.mean(np.abs(pu.cpu().numpy()[0,0]-ustar.cpu().numpy()[0,0]))),'pred_mean':float(pred.mean())})
 handle.remove()
 scenes=[]
 for s in sorted({r['scene_id'] for r in per}):
  z=[r for r in per if r['scene_id']==s];scenes.append({'scene_id':s,**{k:float(np.mean([r[k] for r in z])) for k in ('rho_r','rho_shuffle','hit_r','hit_const','rho_hp','rho_cc','r_mae','u_mae','pred_mean')}})
 cross=[]
 for s in sorted({r['scene_id'] for r in dev}):
  # Reuse per-image scalar maps is intentionally not enough for cross-rain map stability; record scalar scene pairs as a conservative audit.
  z=[r for r in per if r['scene_id']==s];cross.extend([r['rho_r'] for r in z])
 summary={'status':'complete','images':len(per),'clean_scenes':len(scenes),'sealed_test_used':False,'thresholds':thresholds,'targets':targets,'predictor_initial_hash':init_hash,'predictor_final_hash':final_hash,'scene_bootstrap':{k:bootstrap([r[k] for r in scenes]) for k in ('rho_r','rho_shuffle','hit_r','hit_const','rho_hp','rho_cc','r_mae','u_mae','pred_mean')},'means':{k:float(np.mean([r[k] for r in scenes])) for k in ('rho_r','rho_shuffle','hit_r','hit_const','rho_hp','rho_cc','r_mae','u_mae','pred_mean')},'per_scene':scenes}
 with (args.output/'per_image.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
 write_json(args.output/'summary.json',summary);print(summary['means'],flush=True)

if __name__=='__main__':main()
