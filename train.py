"""Minimal controlled baseline, with CPU smoke and measured GPU probe path."""
import argparse
import json
from pathlib import Path
import random
import shutil
import signal
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, build_model, provenance, read_rgb, sha256, write_json
from metrics import mse_psnr


def sample_batch(rows, root, batch_size, patch, rng):
    inputs, targets = [], []
    for _ in range(batch_size):
        row = rows[rng.randrange(len(rows))]
        a, b = read_rgb(root/row['input_path']), read_rgb(root/row['gt_path'])
        if a.shape != b.shape:
            raise ValueError('Dataset shape changed')
        h,w = a.shape[:2]
        if min(h,w) < patch:
            raise ValueError('Patch exceeds image; protocol does not resize')
        y,x = rng.randrange(h-patch+1),rng.randrange(w-patch+1)
        a,b = a[y:y+patch,x:x+patch], b[y:y+patch,x:x+patch]
        rotation, flip = rng.randrange(4), rng.randrange(2)
        a,b = np.rot90(a,rotation), np.rot90(b,rotation)
        if flip:
            a,b = np.flip(a,1),np.flip(b,1)
        inputs.append(torch.from_numpy(np.ascontiguousarray(a)).permute(2,0,1).float()/255)
        targets.append(torch.from_numpy(np.ascontiguousarray(b)).permute(2,0,1).float()/255)
    return torch.stack(inputs),torch.stack(targets)


@torch.inference_mode()
def validate(model, rows, root, device):
    model.eval()
    from common import pad_input
    values=[]
    for row in rows:
        a=read_rgb(root/row['input_path']);b=read_rgb(root/row['gt_path']).astype(np.float32)/255
        x=torch.from_numpy(a.astype(np.float32)/255).permute(2,0,1).unsqueeze(0).to(device)
        x,_=pad_input(x)
        y=model(x)[...,:a.shape[0],:a.shape[1]].clamp(0,1)[0].permute(1,2,0).cpu().numpy()
        if not np.isfinite(y).all():
            raise ValueError(f'Nonfinite validation output: {row["sample_id"]}')
        values.append({'sample_id':row['sample_id'],'psnr':mse_psnr(y,b,1)[1]})
    model.train()
    return float(np.mean([r['psnr'] for r in values])),values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'project/configs/baseline_rain200l_v2.json')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--max-steps',type=int,help='Probe or interrupted budget; scheduler retains planned total')
    p.add_argument('--smoke',action='store_true',help='1–3 CPU 32x32 steps, no official training claim')
    p.add_argument('--smoke-checkpoint',action='store_true',help='Save explicitly labelled smoke state for resume regression')
    p.add_argument('--resume',type=Path)
    p.add_argument('--probe-validation',action='store_true',help='Time the fixed 30-scene dev panel after a short probe')
    args=p.parse_args()
    if args.smoke_checkpoint and not args.smoke:
        raise ValueError('--smoke-checkpoint requires --smoke')
    if args.probe_validation and (args.smoke or args.max_steps is None or not 1<=args.max_steps<=100):
        raise ValueError('Validation probe requires 1–100 explicit normal probe updates')
    if args.output.exists():
        raise FileExistsError('Choose a fresh output; resume can target a new run')
    config=json.loads(args.config.read_text())
    if 'allow_tf32' in config:
        torch.backends.cuda.matmul.allow_tf32=config['allow_tf32']
        torch.backends.cudnn.allow_tf32=config['allow_tf32']
    manifest=ROOT/config['manifest']
    if sha256(manifest)!=config['manifest_sha256']:
        raise ValueError('Manifest hash changed')
    rows=list(map(json.loads,manifest.read_text().splitlines()))
    train=[r for r in rows if r['project_split']=='train']
    dev={}
    for row in sorted(rows,key=lambda r:int(r['sample_id'].split('/')[1])):
        if row['project_split']=='dev':dev.setdefault(row['scene_id'],row)
    dev=list(dev.values())
    if len(train)!=1620 or len(dev)!=30 or {r['scene_id'] for r in train}&{r['scene_id'] for r in dev}:
        raise ValueError('Unexpected/overlapping split')
    # Verify all input and target files used by training or checkpoint selection once.
    for row in train+dev:
        for kind,pathkey in (('input','input_path'),('gt','gt_path')):
            if sha256(ROOT/'datasets/Rain200L'/row[pathkey])!=row[kind]['sha256']:
                raise ValueError(f'Dataset changed: {row[pathkey]}')
    torch.set_num_threads(2)
    torch.manual_seed(config['seed'])
    rng=random.Random(config['seed'])
    device=torch.device('cpu' if args.smoke else args.device)
    model=build_model(config['seed']).to(device).train()
    # Restore RNG state below, after all model construction and loading.
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'],betas=tuple(config['betas']))
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['planned_updates'],eta_min=config['eta_min'])
    begin,best=0,-float('inf')
    if args.resume:
        state=torch.load(args.resume,map_location='cpu',weights_only=False)  # only this project's local training files
        if state['config']!=config:
            raise ValueError('Resume configuration differs')
        if bool(state.get('smoke_only',False))!=args.smoke:
            raise ValueError('Cannot mix smoke and actual training checkpoints')
        model.load_state_dict(state['params'],strict=True)
        optimizer.load_state_dict(state['optimizer']);scheduler.load_state_dict(state['scheduler'])
        begin,best=state['step'],state['best_psnr']
        rng.setstate(state['python_rng']);torch.set_rng_state(state['torch_rng'])
        if device.type=='cuda' and state.get('cuda_rng') is not None:torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        previous_best = args.resume.parent/'best.pth'
        if np.isfinite(best):
            if not previous_best.is_file():
                raise ValueError('Resume checkpoint has a best score but its best.pth is unavailable')
            best_state=torch.load(previous_best,map_location='cpu',weights_only=False)
            if best_state['config']!=config or best_state['best_psnr']!=best:
                raise ValueError('Previous best.pth does not match resume state')
    steps=(args.max_steps if args.max_steps is not None else 1) if args.smoke else (args.max_steps if args.max_steps is not None else config['planned_updates']-begin)
    if args.smoke and not 1<=steps<=3:
        raise ValueError('CPU smoke is limited to 1–3 steps')
    if steps<1 or begin+steps>config['planned_updates']:
        raise ValueError('Invalid update budget')
    patch,batch,accum=(32,1,1) if args.smoke else (config['patch_size'],config['batch_size'],config['gradient_accumulation'])
    args.output.mkdir(parents=True)
    if args.resume and np.isfinite(best):
        shutil.copy2(previous_best,args.output/'best.pth')
    meta={**provenance(),'device':str(device),'actual_device':str(device),'config':config,'training_config_sha256':sha256(args.config),
          'smoke_only':args.smoke,'actual_patch':patch,'actual_batch':batch,'actual_accumulation':accum,
          'requested_updates':steps,'begin_update':begin,'validation_samples':[r['sample_id'] for r in dev],
          'initialization':'resumed local run' if args.resume else config['initialization'],
          'resume_sha256':sha256(args.resume) if args.resume else None}
    if device.type=='cuda':
        meta['gpu_name']=torch.cuda.get_device_name(device);torch.cuda.reset_peak_memory_stats(device)
        meta['cuda_backend']={'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,
                              'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,
                              'cudnn_benchmark':torch.backends.cudnn.benchmark,
                              'cudnn_deterministic':torch.backends.cudnn.deterministic}
    write_json(args.output/'config.json',meta)
    times=[]
    stop_request={'signal':None}
    previous_handlers={}
    for sig in (signal.SIGTERM,signal.SIGINT):
        previous_handlers[sig]=signal.getsignal(sig)
        signal.signal(sig,lambda signum,frame:stop_request.update(signal=signum))

    def save(name,step):
        state={'params':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),
               'step':step,'best_psnr':best,'config':config,'python_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),
               'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else None,
               'manifest_sha256':sha256(manifest),'smoke_only':args.smoke}
        temp=args.output/(name+'.tmp');torch.save(state,temp);temp.replace(args.output/(name+'.pth'))

    last_update=begin
    validation_times=[]
    wall_start=time.perf_counter()
    with (args.output/'updates.jsonl').open('a') as log:
        for step in range(begin+1,begin+steps+1):
            if device.type=='cuda':torch.cuda.synchronize(device)
            start=time.perf_counter();optimizer.zero_grad(set_to_none=True);loss_total=0.
            for _ in range(accum):
                x,y=sample_batch(train,ROOT/'datasets/Rain200L',batch,patch,rng)
                prediction=model(x.to(device));loss=F.l1_loss(prediction,y.to(device))
                if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
                (loss/accum).backward();loss_total+=float(loss.detach())/accum
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'])
            if not torch.isfinite(norm):raise ValueError('Nonfinite gradients')
            optimizer.step();scheduler.step()
            last_update=step
            if device.type=='cuda':torch.cuda.synchronize(device)
            elapsed=time.perf_counter()-start;times.append(elapsed)
            entry={'update':step,'l1':loss_total,'gradient_norm_before_clip':float(norm),
                   'lr_after_update':scheduler.get_last_lr()[0],'seconds_including_data_transfer':elapsed}
            log.write(json.dumps(entry)+'\n');log.flush()
            if step%10==0 or args.smoke:print(entry,flush=True)
            if not args.smoke and step%config['validation_interval']==0:
                val_start=time.perf_counter()
                psnr,per_image=validate(model,dev,ROOT/'datasets/Rain200L',device)
                validation_times.append(time.perf_counter()-val_start)
                write_json(args.output/f'dev_{step}.json',{'mean_rgb_float_psnr':psnr,'per_image':per_image})
                if psnr>best:best=psnr;save('best',step)
                save('latest',step)
                print({'validation_update':step,'dev_rgb_psnr':psnr,'best_psnr':best,
                       'validation_seconds':validation_times[-1]},flush=True)
            if step%10==0 or args.smoke or stop_request['signal'] is not None:
                write_json(args.output/'progress.json',{'status':'stopping' if stop_request['signal'] else 'running',
                           'last_update':step,'planned_updates':config['planned_updates'],
                           'best_dev_psnr':best if np.isfinite(best) else None,
                           'recent_update_seconds_median':float(np.median(times[-30:])),
                           'wall_seconds':time.perf_counter()-wall_start,
                           'stop_signal':stop_request['signal']})
            if stop_request['signal'] is not None:
                break
    if not args.smoke:save('latest',last_update)
    final=last_update==config['planned_updates'] and not args.smoke
    if args.smoke_checkpoint:save('smoke_latest',last_update)
    if final:
        save('final',last_update)
        # Checkpoint is already selected on the fixed 30-scene panel. Evaluate
        # all 180 development pairs for the report, without using sealed tests.
        best_state=torch.load(args.output/'best.pth',map_location='cpu',weights_only=False)
        model.load_state_dict(best_state['params'],strict=True)
        final_mean,final_rows=validate(model,[r for r in rows if r['project_split']=='dev'],ROOT/'datasets/Rain200L',device)
        write_json(args.output/'best_all_dev.json',{'checkpoint_sha256':sha256(args.output/'best.pth'),
                    'checkpoint_step':best_state['step'],'mean_rgb_float_psnr':final_mean,'per_image':final_rows})
    report={'status':'stopped_at_update_boundary' if stop_request['signal'] else 'smoke_passed' if args.smoke else 'planned_updates_complete' if final else 'probe_or_partial_updates_complete',
            'updates_run':last_update-begin,'total_updates':last_update,'seconds_per_update':times,
            'validation_seconds':validation_times,'stop_signal':stop_request['signal'],
            'median_seconds_after_first':float(np.median(times[1:] or times)),
            'trained_baseline_claim':final,'smoke_checkpoint_saved':args.smoke_checkpoint}
    if device.type=='cuda':
        report.update({'peak_allocated_bytes':torch.cuda.max_memory_allocated(device),
                       'peak_reserved_bytes':torch.cuda.max_memory_reserved(device)})
    if args.probe_validation:
        if device.type=='cuda':torch.cuda.synchronize(device)
        start=time.perf_counter()
        probe_mean,probe_rows=validate(model,dev,ROOT/'datasets/Rain200L',device)
        if device.type=='cuda':torch.cuda.synchronize(device)
        report['probe_validation_seconds']=time.perf_counter()-start
        write_json(args.output/'probe_validation.json',{'mean_rgb_float_psnr':probe_mean,'per_image':probe_rows,
                    'status':'short training probe; not a converged baseline'})
        if device.type=='cuda':
            report['peak_allocated_including_validation_bytes']=torch.cuda.max_memory_allocated(device)
            report['peak_reserved_including_validation_bytes']=torch.cuda.max_memory_reserved(device)
    write_json(args.output/'completion.json',report)
    write_json(args.output/'progress.json',{k:v for k,v in report.items() if k!='seconds_per_update'})
    for sig,handler in previous_handlers.items():signal.signal(sig,handler)
    print({k:v for k,v in report.items() if k!='seconds_per_update'},flush=True)


if __name__=='__main__':
    main()
