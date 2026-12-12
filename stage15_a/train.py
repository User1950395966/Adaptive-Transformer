"""Fixed-budget trainer, evaluation endpoints and restart ledger."""
import csv
import importlib.metadata
import json
import math
import os
import random
import signal
import time

import lpips
import numpy as np
import torch
from torch.nn import functional as F

from common import pad_input, sha256, to_uint8, write_json
from metrics import evaluate
from .data import CAL, P1, RUN, STEPS, atomic_torch, digest_bytes, durable_line, state_hash
from .model import MODES, Model


def setup():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)


def metric_net(device):
    return lpips.LPIPS(net='alex', version='0.1', verbose=False).to(device).eval().requires_grad_(False)


def losses(model, net, x, gt):
    pred, aux = model(x, return_aux=True)
    l1 = F.l1_loss(pred,gt)
    if model.kind == 'M_L1':
        return {'total':l1,'l1':l1},pred
    fft = F.l1_loss(*(torch.view_as_real(torch.fft.rfft2(t,norm='ortho')) for t in (pred,gt)))
    perceptual = net(pred.clamp(0,1), gt, normalize=True).mean()
    total = l1 + .05*fft + .05*perceptual
    terms = dict(l1=l1,fft=fft,lpips=perceptual)
    if MODES[model.kind][0]:
        assert len(aux['clean']) == 14
        target, _ = pad_input((x-gt).abs().mean(1,keepdim=True))
        metadata = aux['padding']
        keep = F.pad(torch.ones_like(x[:,:1]), (0,metadata['pad_right'],0,metadata['pad_bottom']))
        cs = []
        for w in aux['clean'].values():
            size = w.shape[-2:]
            valid = F.interpolate(keep, size=size, mode='area') == 1
            cstar = 1-(F.interpolate(target,size=size,mode='area')/0.12941177189350128).clamp(0,1)
            e = F.smooth_l1_loss(w,cstar,beta=.05,reduction='none')
            cs.append((e*valid).sum()/valid.sum().clamp_min(1))
        terms['clean'] = torch.stack(cs).mean()
        total = total + .02*terms['clean']
    return dict(total=total,**terms),pred


def gradient_groups(model):
    groups = {}
    for name,p in model.named_parameters():
        n = name.split('.')
        group = 'encoder' if n[1].startswith('encoder') or n[1]=='patch_embed' else 'other'
        if 'attn' in n:
            group = {'clean':'clean','fusion_dw':'fusion','fuse1':'fusion','fuse2':'fusion',
                     'proj_in_s':'spatial','dw_s':'spatial','proj_out_s':'spatial','log_tau':'spatial',
                     'raw_gamma':'spatial','rel_bias':'spatial'}.get(n[n.index('attn')+1],'channel')
        if p.grad is not None:
            groups.setdefault(group,[]).append(p.grad.detach().norm().square())
    return {group:float(torch.stack(vals).sum().sqrt()) for group,vals in groups.items()}


def optimizer(model):
    op = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9,.999), weight_decay=1e-4)
    return op, torch.optim.lr_scheduler.CosineAnnealingLR(op, T_max=STEPS, eta_min=1e-6)


def update(model, net, opt, scheduler, batch, micro, detail=False):
    opt.zero_grad(set_to_none=True)
    stats = {}
    for x,gt in zip(*(t.split(micro) for t in batch)):
        terms,_ = losses(model,net,x,gt)
        factor = len(x)/len(batch[0])
        (terms['total']*factor).backward()
        for key,v in terms.items():
            stats[key] = stats.get(key,0.) + factor*float(v.detach())
    if not all(math.isfinite(v) for v in stats.values()):
        raise ValueError('non-finite loss')
    if detail:
        stats['gradient_groups'] = gradient_groups(model)
    norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), .01, error_if_nonfinite=True))
    opt.step()
    scheduler.step()
    return dict(**stats, lr=scheduler.get_last_lr()[0], gradient_norm=norm, clip_factor=min(1,.01/(norm+1e-6)))


def to_hwc(x):
    return x[0].permute(1,2,0).cpu().numpy()


@torch.inference_mode()
def score(model, net, data, ids, purpose, full):
    training = model.training
    model.eval()
    out = []
    try:
        for sid in ids:
            t0 = time.perf_counter()
            x = data.whole(sid,'input',purpose)
            gt = data.whole(sid,'gt',purpose)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            yp = model(x).clamp(0,1)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            lp = float(net(yp,gt,normalize=True).mean())
            y,g = to_hwc(yp),to_hwc(gt)
            assert np.isfinite(y).all() and math.isfinite(lp)
            if full:
                ms = evaluate(y,g,'project_rgb_float')
                ms.update({f'y8_{k}':v for k,v in evaluate(to_uint8(y),to_uint8(g),'official_y8').items()})
            else:
                mse = float(np.mean((y.astype(np.float64)-g)**2))
                ms = dict(mse=mse)
            out.append(dict(sample_id=sid,scene_id=data.allowed[sid]['scene_id'],lpips=lp,**ms,
                            output_sha256=digest_bytes(y.tobytes()), io_sec=t1-t0,model_sec=t2-t1,metric_sec=time.perf_counter()-t2))
        return out
    finally:
        model.train(training)


def panel_j(rows):
    cal = json.loads(CAL.read_text())
    return float(np.mean([r['mse'] for r in rows]))/cal['M0']+.10*float(np.mean([r['lpips'] for r in rows]))/cal['P0']


def capture_rng():
    return dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),python=random.getstate(),numpy=np.random.get_state())


def restore_rng(rng):
    torch.set_rng_state(rng['torch'])
    torch.cuda.set_rng_state_all(rng['cuda'])
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])


def read_checkpoint(path):
    return torch.load(path,map_location='cpu',weights_only=False)


def csv_write(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def train(out, kind, seed, data, net, tab, micro, binding, *, limit=STEPS, probe=False):
    import hashlib
    out.mkdir(parents=True,exist_ok=True)
    stop = []
    def request_stop(signum, frame):
        stop.append(signum)
    for sig in (signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,request_stop)
    start_time = time.perf_counter()
    times = []
    model = Model(kind,seed).cuda().train()
    opt, sched = optimizer(model)
    init = state_hash(model.state_dict())
    contract = dict(**binding,kind=kind,seed=seed,micro=micro,accumulation=8//micro,initial_state_sha256=init,
                    sampling_sha256=digest_bytes(tab.tobytes()),probe=probe)
    best, step = None, 0
    latest = out/'latest.pth'
    if latest.exists():
        state = read_checkpoint(latest)
        step, best = state['step'],state['best_j']
        assert state['contract']==contract and state['next_batch_index']==step==state['scheduler']['last_epoch']
        if step < STEPS:
            assert state['next_batch_sha256']==digest_bytes(tab[step].tobytes())
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        sched.load_state_dict(state['scheduler'])
        restore_rng(state['rng'])
        del state
    elif (out/'final.pth').exists():
        raise ValueError('final without latest; cannot reconstruct trajectory')
    elif not probe:
        init_path = RUN/'initial'/str(seed)/(kind+'.pth')
        init_path.parent.mkdir(parents=True,exist_ok=True)
        if init_path.exists():
            assert read_checkpoint(init_path)['state_sha256']==init
        else:
            atomic_torch(init_path,dict(model={k:v.cpu() for k,v in model.state_dict().items()},state_sha256=init,contract=contract))
    start_step = step
    ledger = out/'updates.jsonl'
    previous = []
    if ledger.exists():
        with ledger.open() as f:
            for ln in f:
                try:
                    previous.append(json.loads(ln))
                except ValueError:
                    if f.read(1):
                        raise ValueError('Corrupt non-terminal ledger row')
                    # Drop only a torn terminal row; retain this as an uncertain attempt below.
                    raw = ledger.read_bytes()
                    ledger.write_bytes(raw[:raw.rfind(b'\n')+1])
                    previous.append(dict(event='torn'))
                    break
    highest = max((r['step'] for r in previous if r['event']=='completed'),default=0)
    repeated = sum(r.get('repeated',False) for r in previous if r['event']=='completed')
    uncertain = max(0,sum(r['event']=='begin' for r in previous)-sum(r['event']=='completed' for r in previous))
    def snapshot():
        return dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),step=step,
                    next_batch_index=step,next_batch_sha256=digest_bytes(tab[step].tobytes()) if step<STEPS else None,
                    best_j=best,rng=capture_rng(),contract=contract)
    torch.cuda.reset_peak_memory_stats()
    save_sec, panel_sec = 0.,0.
    with ledger.open('a') as f:
        durable_line(f,dict(event='start',step=step,previous_completed_max=highest,previous_unretained=max(0,highest-step),previous_uncertain=uncertain))
        try:
            for ix in range(step,limit):
                t1 = time.perf_counter()
                detail = probe or (ix+1)%100==0 or ix==0
                durable_line(f,dict(event='begin',step=ix+1))
                batch = data.batch(tab[ix],'probe' if probe else 'train')
                st = update(model,net,opt,sched,batch,micro,detail)
                del batch
                step = ix+1
                times.append(time.perf_counter()-t1)
                redo = step<=highest
                repeated += redo
                durable_line(f,dict(event='completed',step=step,repeated=redo,**(st if detail else {})))
                if detail and not probe:
                    print(kind,seed,step,st['total'],torch.cuda.max_memory_allocated(),flush=True)
                if step%1000==0 or (probe and step==limit):
                    tp = time.perf_counter()
                    per = score(model,net,data,data.panel,'panel',False)
                    j = panel_j(per)
                    panel_sec += time.perf_counter()-tp
                    write_json(out/f'panel_{step}.json',dict(J_val=j,rows=per))
                    if best is None or j<best:
                        best = j
                        ts = time.perf_counter()
                        atomic_torch(out/'best.pth',snapshot())
                        save_sec += time.perf_counter()-ts
                if step%500==0 or step==limit or stop:
                    ts = time.perf_counter()
                    atomic_torch(latest,snapshot())
                    save_sec += time.perf_counter()-ts
                if stop:
                    break
        except BaseException as e:
            write_json(out/'technical_failure.json',dict(kind=kind,seed=seed,last_complete_step=step,error=repr(e),
                                                        batch=tab[step].tolist() if step<STEPS else None))
            raise
    done = step==limit
    if done and not probe:
        assert step==STEPS and best is not None
        if not (out/'final.pth').exists():
            os.link(latest,out/'final.pth')
        for field in ('final','best'):
            if (out/f'{field}_dev.csv').exists():
                continue
            path=out/f'{field}.pth'
            cp=read_checkpoint(path)
            assert cp['contract']==contract and (cp['step']==STEPS if field=='final' else cp['step']%1000==0)
            model.load_state_dict(cp['model'])
            tables = score(model,net,data,data.dev,'evaluate',True)
            ch=sha256(path)
            csv_write(out/f'{field}_dev.csv',[dict(**r,kind=kind,seed=seed,endpoint=field,checkpoint_update=cp['step'],checkpoint_sha256=ch) for r in tables])
            del cp
    report = dict(status=('probe_complete' if probe else 'complete') if done else 'interrupted',kind=kind,seed=seed,
                  updates=step,new_updates=step-start_step,repeated=repeated,uncertain_attempts=uncertain,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  median_step_sec=float(np.median(times[1:] or times)) if times else None,elapsed_sec=time.perf_counter()-start_time,
                  panel_sec=panel_sec, save_sec=save_sec,checkpoint_bytes=latest.stat().st_size,contract=contract,
                  sealed_test_pixels_read=data.sealed_test_pixels_read)
    write_json(out/'training.json',report)
    return report
