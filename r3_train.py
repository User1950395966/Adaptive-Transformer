"""R3 matched-budget training for T0/T1/T2."""
import argparse,json,random,time
from pathlib import Path
import numpy as np,torch,torch.nn.functional as F
from common import ROOT,sha256,write_json,build_model,load_checkpoint
from drd_sparse_model import make_model
from train import sample_batch
from r2_train_components import rows_and_contract,validate

def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['t0','t1','t2'],required=True);p.add_argument('--seed',type=int,choices=[20261117,20261118],required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--updates',type=int,default=3000);args=p.parse_args()
 if args.output.exists():raise FileExistsError(args.output)
 if args.updates!=3000:raise ValueError('R3 fixed budget')
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2);random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed);torch.cuda.manual_seed_all(args.seed)
 manifest,train,dev=rows_and_contract(); mode={'t0':'zero','t1':'zero','t2':'d'}[args.mode]
 if args.mode=='t0': model=build_model(seed=args.seed);load_checkpoint(model,args.checkpoint)
 else: model=make_model(args.checkpoint,mode=mode)
 model=model.cuda().train(); device=torch.device('cuda');
 # T0 has no added component; T1/T2 train their new heads plus the AST-v2 backbone under the matched budget.
 if args.mode=='t0':
  model.decoder_level2[0].attn=model.decoder_level2[0].attn
  params=list(model.parameters())
 else: params=list(model.parameters())
 opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4,betas=(.9,.999));sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=3000,eta_min=1e-6);rng=random.Random(args.seed)
 args.output.mkdir(parents=True); write_json(args.output/'config.json',{'mode':args.mode,'seed':args.seed,'updates':3000,'checkpoint':str(args.checkpoint),'checkpoint_sha256':sha256(args.checkpoint),'manifest_sha256':sha256(manifest),'device':'cuda','allow_tf32':False,'layer':'decoder_level2.0.attn'})
 vals=[]; start=time.perf_counter()
 for step in range(1,3001):
  opt.zero_grad(set_to_none=True);total=0.
  for _ in range(4):
   x,y=sample_batch(train,ROOT/'datasets/Rain200L',2,128,rng);pred=model(x.cuda());loss=F.l1_loss(pred,y.cuda());(loss/4).backward();total+=float(loss.detach())/4
  grad=torch.nn.utils.clip_grad_norm_(params,.01)
  if not torch.isfinite(grad):raise ValueError('nonfinite grad')
  opt.step();sched.step()
  if step%500==0:
   per=validate(model,dev,device); ps=float(np.mean([r['psnr'] for r in per])); vals.append({'update':step,'loss':total,'dev_psnr':ps});write_json(args.output/f'dev_{step}.json',{'mean_rgb_float_psnr':ps,'per_image':per});print({'mode':args.mode,'seed':args.seed,'step':step,'psnr':ps},flush=True)
 state={'params':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'step':3000,'config':json.loads((args.output/'config.json').read_text()),'python_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()};torch.save(state,args.output/'latest.pth');torch.save(state,args.output/'final.pth');torch.save(state,args.output/'best.pth')
 write_json(args.output/'training.json',{'status':'complete','mode':args.mode,'seed':args.seed,'updates':3000,'validation':vals,'elapsed_seconds':time.perf_counter()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),'peak_reserved_bytes':torch.cuda.max_memory_reserved(device),'sealed_test_used':False})

if __name__=='__main__':main()
