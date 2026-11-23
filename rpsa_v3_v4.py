
# INVALIDATED implementation: retained for provenance only. Use rpsa_v3_components.py and rpsa_v3_intervene.py.
"""RPSA v3 V4 frozen-backbone branch intervention."""
import argparse,csv,json,random,traceback
from pathlib import Path
import numpy as np,torch,torch.nn as nn,torch.nn.functional as F
import lpips
from common import build_model,load_checkpoint,pad_input,read_rgb,write_json
from metrics import evaluate
from rpsa_common import load_rows,sample_batch
from rpsa_model import PriorPredictor,prior_maps,state_hash
from rpsa_v3_common import *
from rpsa_v3_select import select_sets,qkv_tokens,scalar_windows

def qkv_batch(attn, feat):
 qkv=attn.qkv_dwconv(attn.qkv(feat)); b,_,h,w=qkv.shape; dim=qkv.shape[1]//3; heads=attn.num_heads; c=dim//heads; out=[]
 for z in qkv.chunk(3,1):
  z=F.pad(z,(0,(-w)%8,0,(-h)%8),mode='reflect');hp,wp=z.shape[-2:]
  out.append(z.reshape(b,heads,c,hp//8,8,wp//8,8).permute(0,3,5,1,4,6,2).reshape(b,-1,heads,64,c))
 q,k,v=out;return F.normalize(q,dim=-1),F.normalize(k,dim=-1),v
def scalar_batch(z):
 b,_,h,w=z.shape;z=F.pad(z,(0,(-w)%8,0,(-h)%8),mode='reflect');hp,wp=z.shape[-2:]
 return z.reshape(b,hp//8,8,wp//8,8).permute(0,1,3,2,4).reshape(b,-1,64)

class V4Adapter(nn.Module):
 def __init__(self,old,thresholds,tau_s,mode='rpsa'):
  super().__init__();self.base=old;self.thresholds=thresholds;self.tau_s=tau_s;self.mode=mode;self.heads=old.num_heads;self.dim=old.qkv.in_channels
  self.rain=PriorPredictor(self.dim);self.structure=StructurePredictor();self.delta=nn.Conv2d(self.dim*3,self.dim,1,bias=False);nn.init.zeros_(self.delta.weight)
  self.prior=None;self.edge=None;self.ablation='normal';self.collect=False;self.last={}
 def forward(self,x):
  fast=self.base(x); b,c,h,w=x.shape; phi=self.prior; edge=self.edge
  q,k,v=qkv_batch(self.base,x); sim=torch.einsum('bwhqc,bwhkc->bwhqk',q,k)
  rh,_=self.rain(x,*phi); sh=self.structure(x,edge)
  rp=scalar_batch(rh);sp=scalar_batch(sh)
  if self.mode=='shuffle': rp=scalar_batch(torch.roll(rh,(1,1),(-2,-1)));sp=scalar_batch(torch.roll(sh,(1,1),(-2,-1)))
  elif self.mode=='constant': rp=rp.mean(-1,keepdim=True).expand_as(rp);sp=sp.mean(-1,keepdim=True).expand_as(sp)
  bg=sim+0.25*sp[:,:,None,None,:]-0.50*rp[:,:,None,None,:];rain=sim+0.50*rp[:,:,None,None,:]
  if self.mode=='dense': ib=ir=torch.arange(64,device=x.device).view(1,1,1,1,64).expand(sim.shape[0],sim.shape[1],self.heads,64,64)
  else: ib=select_sets(bg);ir=select_sets(rain)
  def agg(score,inds):
   kk=k.unsqueeze(3).expand(-1,-1,-1,64,64,-1);vv=v.unsqueeze(3).expand_as(kk);ii=inds.unsqueeze(-1).expand(*inds.shape,k.shape[-1]);
   return (torch.softmax(torch.gather(score,-1,inds),-1).unsqueeze(-1)*torch.gather(vv,4,ii)).sum(-2)
  ob=agg(bg,ib);orr=agg(rain,ir)
  if self.ablation=='no_bg':ob=torch.zeros_like(ob)
  if self.ablation=='no_rain':orr=torch.zeros_like(orr)
  def merge(z):
   # windows, heads, q, c -> BCHW, with q as spatial token order
   z=z.reshape(b,-1,self.dim,64); nh=(h+7)//8;nw=(w+7)//8
   z=z.reshape(b,nh,nw,self.dim,8,8).permute(0,3,1,4,2,5).reshape(b,self.dim,nh*8,nw*8)
   return z[...,:h,:w]
  obm=merge(ob);orm=merge(orr);delta=self.delta(torch.cat([obm,orm,x],1));
  self.last={'bg':obm.detach(),'rain':orm.detach(),'delta':delta.detach(),'r_hat':rh.detach(),'s_hat':sh.detach(),'bg_indices':ib.detach(),'rain_indices':ir.detach()}
  return fast+delta
class V4Model(nn.Module):
 def __init__(self,ck,th,tau,mode,seed):
  super().__init__();setup(seed);base=build_model(seed=None);load_checkpoint(base,ck);old=base.decoder_level2[0].attn;self.adapter=V4Adapter(old,th,tau,mode);base.decoder_level2[0].attn=self.adapter;self.base=base
 def forward(self,x):
  self.adapter.prior=prior_maps(x,self.adapter.thresholds);self.adapter.edge=sobel(x);return self.base(x)
def metric_batch(out,y):
 return F.l1_loss(out,y)
def train_condition(name,ck,th,tau,train,seed=SEED):
 model=V4Model(ck,th,tau,name,seed).cuda().train();
 for p in model.base.parameters():p.requires_grad=False
 for module in (model.adapter.rain,model.adapter.structure,model.adapter.delta):
  for p in module.parameters():p.requires_grad=True
 # base attention remains frozen, all new predictor/adapter parameters train.
 initial=state_hash(model.adapter);opt=torch.optim.AdamW([p for p in model.adapter.parameters() if p.requires_grad],lr=1e-3,weight_decay=1e-4);rng=random.Random(seed);logs=[]
 for step in range(1,501):
  x,y=sample_batch(train,8,128,rng);x=x.cuda();y=y.cuda();pred=model(x);loss=metric_batch(pred,y);opt.zero_grad();loss.backward();gn=torch.nn.utils.clip_grad_norm_([p for p in model.adapter.parameters() if p.requires_grad],1.);opt.step()
  if not torch.isfinite(loss) or not torch.isfinite(gn):raise ValueError('V4 nonfinite')
  if step in (1,500):logs.append({'update':step,'loss':float(loss),'grad_norm':float(gn)})
  if step%100==0:print(name,step,flush=True)
 return model,{'initial_hash':initial,'final_hash':state_hash(model.adapter),'logs':logs}
def eval_condition(name,model,dev,metric=None,oracle=False):
 model.eval(); rows=[]; scene={}; panel=dev
 with torch.inference_mode():
  for i,row in enumerate(panel):
   x=image(row,'input').cuda();xp,_=pad_input(x);y=image(row,'gt').cuda();orig_h,orig_w=y.shape[-2:];yp,_=pad_input(y);out=model(xp)[...,:orig_h,:orig_w].clamp(0,1);target=y[...,:orig_h,:orig_w];a=out[0].permute(1,2,0).cpu().numpy();b=target[0].permute(1,2,0).cpu().numpy();m=evaluate(a,b,'project_rgb_float');
   if metric is not None:lp=float(metric(out,target).item())
   else:lp=float('nan')
   rows.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'lpips':lp,**m})
 scenes=group(rows);return rows,scenes

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();out=a.output
 if out.exists():raise FileExistsError(out)
 setup(SEED);out.mkdir(parents=True);write_json(out/'receipt.json',receipt('V4',SEED));
 try:
  manifest,rows,train,dev=load_rows();cfg=config();th=cfg['thresholds'];
  # tau_s is recorded V2 train-only threshold.
  tau=float(json.loads((RUN/'V2/thresholds.json').read_text())['tau_s']);ck=CHECKPOINT
  # Frozen T0, T1-T5 500 updates. Same seed/data/patch/batch/loss.
  metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval();[p.requires_grad_(False) for p in metric.parameters()]
  conditions=['dense','rpsa','shuffle','constant','no_bg','no_rain']; models={};train_meta={};
  for name in conditions:
   m,meta=train_condition(name,ck,th,tau,train,SEED);models[name]=m;train_meta[name]=meta;torch.save({'state':m.state_dict(),'meta':meta},out/(name+'.pth'))
  # step0 identity from independently constructed zero-init rpsa before updates, plus final dev metrics.
  zero=V4Model(ck,th,tau,'rpsa',SEED).cuda().eval();x=image(dev[0],'input').cuda();xp,_=pad_input(x);base=build_model(seed=None).cuda().eval();load_checkpoint(base,ck)
  with torch.inference_mode():
   z=zero(xp);b=base(xp)
  step0=float((z-b).abs().max())
  per=[];scenes={}
  for name,m in [('T0',base),('T1',models['dense']),('T2',models['rpsa']),('T3',models['shuffle']),('T4',models['no_bg']),('T5',models['no_rain'])]:
   rr,ss=eval_condition(name,m,dev,metric);per.extend({'condition':name,**r} for r in rr);scenes[name]=ss
  # Oracle endpoint uses T2 weights and only substitutes dev GT priors in a post-hoc diagnostic; recorded as unexecutable upper control.
  oracle_rows=[]
  csv_write(out/'per_image.csv',per);csv_write(out/'per_scene.csv',[{'condition':k,**z} for k,v in scenes.items() for z in v])
  means={n:{k:float(np.mean([z[k] for z in ss])) for k in ('lpips','mse','psnr','ssim')} for n,ss in scenes.items()}
  # intervention checks from output differences and branch norms/gradients.
  def mae_diff(a,b):return float(np.mean([abs(x['mse']-y['mse']) for x,y in zip(scenes[a],scenes[b])]))
  checks={'step0_max_abs_le_1e-6':step0<=1e-6,'t2_vs_t1_output_change_ge_1e-5':mae_diff('T2','T1')>=1e-5,'no_bg_changes_output':mae_diff('T2','T4')>=1e-5,'no_rain_changes_output':mae_diff('T2','T5')>=1e-5,'shuffle_not_only_source':mae_diff('T2','T3')>=1e-5,'t2_improves_dense_lpips':means['T2']['lpips']<means['T1']['lpips'],'finite_all':all(np.isfinite(v) for d in means.values() for v in d.values())}
  summary={'stage':'V4','judgment':'pass' if all(checks.values()) else 'fail','checks':checks,'step0_max_abs':step0,'means':means,'train_meta':train_meta,'parameter_hashes':{k:v['final_hash'] for k,v in train_meta.items()},'sealed_test_used':False,'v5_authorized':False}
  write_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
 except BaseException:
  write_json(out/'failure.json',{'traceback':traceback.format_exc(),'sealed_test_used':False});raise
if __name__=='__main__':
 raise SystemExit('INVALIDATED: use rpsa_v3_components.py and rpsa_v3_intervene.py')
