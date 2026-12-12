import argparse, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from common import ROOT, read_rgb, sha256
from stage14_d3ast import make_models

MAN=ROOT/'manifests/rain200l_v1/pairs.jsonl'; DATA=ROOT/'datasets/Rain200L'; RUN=ROOT/'runs/stage14_d3ast_v1_1'
AUX_KINDS={'M1','M3'}

def jdump(path,obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)); tmp.replace(path)

def digest_bytes(b): return hashlib.sha256(b).hexdigest()
def hash_obj(x): return digest_bytes(json.dumps(x,sort_keys=True,separators=(',',':')).encode())

def rows():
    rs=[json.loads(x) for x in MAN.read_text().splitlines()]
    train=[r for r in rs if r['project_split']=='train']; dev=[r for r in rs if r['project_split']=='dev']
    assert len(train)==1620 and len(dev)==180
    return train,dev

def descriptors(train, seed, n=30000):
    rng=random.Random(seed); out=[]
    for i in range(n):
        r=train[rng.randrange(len(train))]; h,w=r['input']['height'],r['input']['width']
        out.append({'sample_id':r['sample_id'],'y':rng.randrange(h-128+1),'x':rng.randrange(w-128+1),'rot90_k':rng.randrange(4),'hflip':rng.randrange(2)})
    return out

def load_cache(train):
    cache={}
    for i,r in enumerate(train,1):
        a=read_rgb(DATA/r['input_path']); b=read_rgb(DATA/r['gt_path'])
        if sha256(DATA/r['input_path']) != r['input']['sha256'] or sha256(DATA/r['gt_path']) != r['gt']['sha256']:
            raise RuntimeError('dataset pixel hash mismatch: '+r['sample_id'])
        cache[r['sample_id']]=(a,b)
        if i%180==0: print('loaded',i,'/',len(train),flush=True)
    return cache

def make_batch(desc, cache, device):
    xs=[]; ys=[]
    for d in desc:
        a,b=cache[d['sample_id']]; y,x=d['y'],d['x']; a=a[y:y+128,x:x+128]; b=b[y:y+128,x:x+128]
        k=d['rot90_k'];
        if k: a=np.rot90(a,k); b=np.rot90(b,k)
        if d['hflip']: a=np.flip(a,1); b=np.flip(b,1)
        xs.append(torch.from_numpy(np.ascontiguousarray(a)).permute(2,0,1).float()/255.)
        ys.append(torch.from_numpy(np.ascontiguousarray(b)).permute(2,0,1).float()/255.)
    return torch.stack(xs).to(device),torch.stack(ys).to(device)

def clean_loss(aux, x, gt):
    if not aux: return x.new_zeros(())
    raw=(x-gt).abs().mean(1,keepdim=True); vals=[]
    for a in aux:
        w=a.get('w');
        if w is None: continue
        target=1-F.interpolate(raw,size=w.shape[-2:],mode='area')/0.12941177189350128
        target=target.clamp(0,1)
        vals.append(F.smooth_l1_loss(w,target,beta=0.05))
    return torch.stack(vals).mean() if vals else x.new_zeros(())

def loss_terms(pred,gt,x,aux,kind):
    l1=(pred-gt).abs().mean()
    if kind=='M_L1':
        fft=pred.new_zeros(()); lp=pred.new_zeros(()); clean=pred.new_zeros(()); total=l1
    else:
        fp=torch.fft.rfft2(pred,norm='ortho'); fg=torch.fft.rfft2(gt,norm='ortho')
        fft=torch.stack([(fp.real-fg.real).abs(),(fp.imag-fg.imag).abs()]).mean()
        lp=LOSS_NET(pred.clamp(0,1)*2-1,gt*2-1).mean()
        clean=clean_loss(aux,x,gt) if kind in AUX_KINDS else pred.new_zeros(())
        total=l1+0.05*fft+0.05*lp+(0.02*clean if kind in AUX_KINDS else 0.)
    return total, {'l1':float(l1.detach()),'fft':float(fft.detach()),'lpips':float(lp.detach()),'clean':float(clean.detach()),'total':float(total.detach())}

@torch.inference_mode()
def panel(model, dev, cache, device):
    model.eval(); vals=[]
    for r in dev:
        a=read_rgb(DATA/r['input_path']).astype(np.float32)/255.; b=read_rgb(DATA/r['gt_path']).astype(np.float32)/255.
        x=torch.from_numpy(a).permute(2,0,1).unsqueeze(0).to(device); y=model(x).clamp(0,1)[0].permute(1,2,0).cpu().numpy()
        mse=float(np.mean((y-b)**2)); vals.append({'sample_id':r['sample_id'],'scene_id':r['scene_id'],'mse':mse,'psnr':float(10*np.log10(1/max(mse,1e-15)))})
    model.train(); return vals

def main():
    global LOSS_NET
    ap=argparse.ArgumentParser(); ap.add_argument('--kind',required=True); ap.add_argument('--seed',type=int,required=True); ap.add_argument('--updates',type=int,default=30000); ap.add_argument('--probe',action='store_true'); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--resume',type=Path)
    a=ap.parse_args(); assert a.kind in ('M_L1','M0','M1','M2','M3')
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.backends.cudnn.deterministic=True; torch.set_num_threads(2)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    train,dev=rows(); desc=descriptors(train,a.seed,30000*8); desc_hash=hash_obj(desc)
    dpath=RUN/'sampling'/f'seed{a.seed}.json'; jdump(dpath,{'seed':a.seed,'updates':30000,'batch':8,'descriptor_count':len(desc),'descriptors':desc,'sha256':desc_hash})
    cache=load_cache(train); device=torch.device('cuda'); model=make_models(a.seed)[a.kind].cuda().train()
    LOSS_NET=lpips.LPIPS(net='alex',version='0.1').cuda().eval()
    for p in LOSS_NET.parameters(): p.requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.999),weight_decay=1e-4)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=30000,eta_min=1e-6)
    a.output.mkdir(parents=True,exist_ok=True)
    start=0
    jdump(a.output/'config.json',{'kind':a.kind,'seed':a.seed,'updates':a.updates,'planned_updates':30000,'patch':128,'batch':8,'optimizer':'AdamW','lr':3e-4,'weight_decay':1e-4,'betas':[.9,.999],'scheduler':'CosineAnnealingLR','eta_min':1e-6,'clip':.01,'sampling_sha256':desc_hash,'manifest_sha256':sha256(MAN),'sealed_test_pixels_read':0,'probe':a.probe,'parameter_count':sum(p.numel() for p in model.parameters())})
    logs=[]; begin=time.perf_counter(); best=float('inf')
    if a.resume:
        state=torch.load(a.resume,map_location='cpu',weights_only=False); model.load_state_dict(state['model'],strict=True); opt.load_state_dict(state['optimizer']); sched.load_state_dict(state['scheduler']); start=int(state['step']); torch.set_rng_state(state['rng']); torch.cuda.set_rng_state_all(state['cuda_rng']);
    for step in range(start+1,a.updates+1):
        batch_desc=desc[(step-1)*8:step*8]; x,gt=make_batch(batch_desc,cache,device); opt.zero_grad(set_to_none=True)
        pred,aux=model(x,return_aux=True); total,parts=loss_terms(pred,gt,x,aux,a.kind); total.backward(); norm=torch.nn.utils.clip_grad_norm_(model.parameters(),.01)
        if not torch.isfinite(norm): raise RuntimeError('nonfinite gradient')
        opt.step(); sched.step(); parts.update({'step':step,'grad_norm':float(norm.detach()),'lr':sched.get_last_lr()[0],'seconds':time.perf_counter()-begin}); logs.append(parts)
        if step%10==0 or step==1: print({'kind':a.kind,'seed':a.seed,**parts},flush=True)
        if step%500==0 or step==a.updates:
            state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'step':step,'seed':a.seed,'kind':a.kind,'sampling_sha256':desc_hash,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
            torch.save(state,a.output/'latest.pth');
        if step%1000==0 and not a.probe:
            vals=panel(model,dev,cache,device); mean=float(np.mean([v['mse'] for v in vals])); jdump(a.output/f'panel_{step}.json',{'mean_mse':mean,'per_image':vals});
            if mean<best: best=mean; torch.save(state,a.output/'best.pth')
    state={'model':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'step':a.updates,'seed':a.seed,'kind':a.kind,'sampling_sha256':desc_hash,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}
    torch.save(state,a.output/'final.pth'); torch.save(state,a.output/'latest.pth');
    if not (a.output/'best.pth').exists(): torch.save(state,a.output/'best.pth')
    jdump(a.output/'training.json',{'status':'probe_complete' if a.probe else 'complete','kind':a.kind,'seed':a.seed,'updates':a.updates,'planned_updates':30000,'elapsed_seconds':time.perf_counter()-begin,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'loss_last':logs[-1],'sealed_test_pixels_read':0})
    with (a.output/'updates.jsonl').open('w') as f:
        for row in logs:f.write(json.dumps(row)+'\n')

if __name__=='__main__': main()
