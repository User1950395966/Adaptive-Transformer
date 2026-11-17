"""R2: identical 500-update frozen-backbone learnability checks for T1-T5."""
import argparse, csv, json, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, pad_input, predict, read_rgb, sha256, write_json
from drd_sparse_model import make_model, freeze_backbone, new_parameters, LAYER
from train import sample_batch
from metrics import evaluate

def rows_and_contract():
    manifest=ROOT/'manifests/rain200l_v1/pairs.jsonl'; rows=[json.loads(x) for x in manifest.read_text().splitlines()]
    train=[r for r in rows if r['project_split']=='train']; dev={}
    for r in sorted(rows,key=lambda x:int(x['sample_id'].split('/')[1])):
        if r['project_split']=='dev': dev.setdefault(r['scene_id'],r)
    dev=list(dev.values())
    if len(train)!=1620 or len(dev)!=30: raise ValueError('split contract')
    for r in train+dev:
        for k in ('input','gt'):
            if sha256(ROOT/'datasets/Rain200L'/r[k+'_path'])!=r[k]['sha256']: raise ValueError('dataset changed')
    return manifest,train,dev

@torch.inference_mode()
def validate(model, dev, device):
    model.eval(); out=[]
    for r in dev:
        a=read_rgb(ROOT/'datasets/Rain200L'/r['input_path']); b=read_rgb(ROOT/'datasets/Rain200L'/r['gt_path']).astype(np.float32)/255
        y,_=predict(model,a); m=evaluate(y.astype(np.float32),b,'project_rgb_float'); out.append({'sample_id':r['sample_id'],'scene_id':r['scene_id'],**m})
    model.train(); return out

def norm(params):
    return float(torch.sqrt(sum((p.grad.detach()**2).sum() for p in params if p.grad is not None)).item())

def main():
    p=argparse.ArgumentParser(); p.add_argument('--mode',choices=['zero','d','shuffle','const','shift'],required=True); p.add_argument('--disable-sparse',action='store_true'); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--updates',type=int,default=500); p.add_argument('--seed',type=int,default=20261117); args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    if args.updates!=500: raise ValueError('R2 budget is fixed at 500 updates')
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.set_num_threads(2)
    manifest,train,dev=rows_and_contract(); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    model=freeze_backbone(make_model(args.checkpoint,mode=args.mode,disable_sparse=args.disable_sparse)).cuda().train(); device=torch.device('cuda')
    params=new_parameters(model); opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4,betas=(.9,.999)); sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=500,eta_min=1e-6); rng=random.Random(args.seed)
    args.output.mkdir(parents=True); torch.cuda.reset_peak_memory_stats(device)
    # Step-0 identity check on a non-zero patch before optimization.
    probe=torch.rand(1,3,128,128,device=device)
    base=make_model(args.checkpoint).cuda().eval();
    with torch.inference_mode():
        p0=base(pad_input(probe)[0]); p1=model.eval()(pad_input(probe)[0]);
    step0_diff=float((p0-p1).abs().max().item()); model.train();
    if step0_diff>1e-6: raise RuntimeError(f'step0 identity failed: {step0_diff}')
    write_json(args.output/'config.json',{'mode':args.mode,'disable_sparse':args.disable_sparse,'seed':args.seed,'updates':500,'checkpoint':str(args.checkpoint),'checkpoint_sha256':sha256(args.checkpoint),'manifest_sha256':sha256(manifest),'layer':LAYER,'device':'cuda','allow_tf32':False,'trainable_new_params':sum(x.numel() for x in params),'step0_max_abs_diff':step0_diff})
    grad_records=[]; start=time.perf_counter()
    for step in range(1,501):
        opt.zero_grad(set_to_none=True); total=0.
        for _ in range(4):
            x,y=sample_batch(train,ROOT/'datasets/Rain200L',2,128,rng); pred=model(x.cuda()); loss=F.l1_loss(pred,y.cuda()); (loss/4).backward(); total+=float(loss.detach())/4
        attn=model.decoder_level2[0].attn; rec=norm([attn.output_proj.weight]); branch=norm([attn.sparse_proj.weight,attn.comp3.weight,attn.comp5.weight]); router=norm([attn.router.weight,attn.router.bias]);
        torch.nn.utils.clip_grad_norm_(params,.01); opt.step(); sched.step()
        if step in (1,500): grad_records.append({'update':step,'loss':total,'reconstruction_gradient_norm':rec,'branch_gradient_norm':branch,'router_gradient_norm':router})
        if step%100==0: print({'mode':args.mode,'update':step,'loss':total},flush=True)
    model.eval(); vals=validate(model,dev,device); model.train()
    state={'params':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'step':500,'config':json.loads((args.output/'config.json').read_text()),'python_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
    torch.save(state,args.output/'latest.pth'); torch.save(state,args.output/'best.pth')
    route=[]
    for r in dev:
        a=read_rgb(ROOT/'datasets/Rain200L'/r['input_path']); x=torch.from_numpy(a.astype(np.float32)/255).permute(2,0,1).unsqueeze(0).cuda(); x=pad_input(x)[0]
        with torch.inference_mode(): model(x)
        g=model.decoder_level2[0].attn.last_gate; ent=-(g*torch.log(g.clamp_min(1e-8))).sum(1); mx=g.max(1).values
        route.append({'sample_id':r['sample_id'],'scene_id':r['scene_id'],'spatial_variance':float(g[:,0].var().item()),'entropy':float(ent.mean().item()),'saturation_fraction':float((mx>.95).float().mean().item()),'min':float(g.min().item()),'max':float(g.max().item())})
    write_json(args.output/'gradients.json',{'records':grad_records,'elapsed_seconds':time.perf_counter()-start})
    write_json(args.output/'dev_metrics.json',{'images':len(vals),'mean':{k:float(np.mean([v[k] for v in vals])) for k in ('mse','psnr','ssim')},'per_image':vals})
    write_json(args.output/'route_stats.json',{'mean':{k:float(np.mean([v[k] for v in route])) for k in ('spatial_variance','entropy','saturation_fraction','min','max')},'per_image':route})
    write_json(args.output/'completion.json',{'status':'complete','mode':args.mode,'updates':500,'step0_max_abs_diff':step0_diff,'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),'peak_reserved_bytes':torch.cuda.max_memory_reserved(device),'sealed_test_used':False})

if __name__=='__main__': main()
