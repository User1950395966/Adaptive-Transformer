"""E5 state loading, per-update checkpointing, and the native input cache."""
import csv
import json
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from rgb_correction_v1_core import CorrectionHead, csv_write, digest, image, object_hash, optimizer, restore_rng, rng_state, sha256
from rgb_correction_v1_e4_core import E4Cache
from rgb_correction_v1_e4_fastcache import aligned_tensors
from rgb_correction_v1_e4_train import slot_values, snapshot_slots
from rgb_correction_v1_e5_batch_audit import actual_loss
from rgb_correction_v1_e5_ledger import atomic_write, durable_json, ExecutionStop, sync_dir


class CurrentCache(E4Cache):
    def __init__(self, train, dev, cal):
        super().__init__(train, dev, cal)
        # The authorized exception applies to previously generated values only.
        self.historical_meta = self.base.meta
        self.base.meta = self.meta = {}
        self.target_cpu = {}

    def batch(self, desc, route, targets=True):
        zs, bs, ys = [], [], []
        for d in desc:
            sid = d['sample_id']
            row = self.allowed[sid]
            z, b = aligned_tensors(self, row, route)
            y, x = d['y'], d['x']
            zs.append(z[..., y-3:y+131, x-3:x+131].clone())
            bs.append(b[..., y:y+128, x:x+128].clone())
            if targets:
                if sid not in self.target_cpu:
                    self.target_cpu[sid] = image(row, 'gt')
                ys.append(self.target_cpu[sid][..., y:y+128, x:x+128].cuda())
        return tuple(map(torch.cat, (zs, bs, ys))) if targets else (torch.cat(zs), torch.cat(bs), None)

    def warm(self, dev, train, out):
        begin = monotonic()
        rows = dev + train
        for i, row in enumerate(rows, 1):
            self.get(row)
            if i%180 == 0:
                print('E5 warm cache', i, '/', len(rows), round(monotonic()-begin), 's', flush=True)
        assert len(self.base.cache) == len(rows), 'cache too small to retain prefetched images'
        durable_json(out/'warm_cache.json', dict(images=len(rows), seconds=monotonic()-begin,
                     native_ram_bytes=self.base.bytes, frozen_hashes=self.frozen_hashes(), optimizer_updates=0))
        current = [{'sample_id':sid, 'B_sha256':r['B_sha256'], 'X_sha256':r['X_sha256'],
                    'B_old_sha256': self.historical_meta.get(sid, {}).get('B_sha256'),
                    'X_old_sha256': self.historical_meta.get(sid, {}).get('X_sha256')} for sid,r in sorted(self.meta.items())]
        csv_write(out/'instance_cache_hashes.csv', current)
        baselines = out/'current_dev_B'
        baselines.mkdir(exist_ok=True)
        for row in dev:
            d = self.get(row)['B']
            p = baselines/(row['sample_id'].replace('/', '_')+'.npz')
            if p.exists():
                with np.load(p) as data:
                    assert digest(data['B']) == digest(d), 'current instance B changed across resume'
            else:
                atomic_write(p, lambda f: np.savez_compressed(f, B=d), immutable=True, binary=True)


def verify_batch(cache, head, metric, desc, route, ids):
    reference = E4Cache.batch(cache, desc, route)
    batch = cache.batch(desc, route)
    assert all(torch.equal(x,y) for x,y in zip(reference[:3], batch))
    assert reference[3] == {**reference[3], **hash_batch(batch, desc)}
    with torch.no_grad():
        assert torch.equal(actual_loss(head, metric, cache.cal, reference), actual_loss(head, metric, cache.cal, (*batch, None)))
    return hash_batch(batch, desc)


def hash_batch(batch, desc):
    z, b, y = batch
    cpu = z.detach().cpu().numpy()
    return dict(z=digest(cpu), z_first108=digest(cpu[:, :108]), slot108=digest(cpu[:, 108:109]),
                slot109=digest(cpu[:, 109:110]), B=digest(b), Y=digest(y), descriptors=object_hash(desc))


def load_schedule(path, expected):
    assert sha256(path) == expected
    groups = {}
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            arr = groups.setdefault(int(r['step']), [])
            assert len(arr) == int(r['item'])
            arr.append(dict(sample_id=r['sample_id'], y=int(r['y']), x=int(r['x'])))
    assert list(groups) == list(range(1,10501)) and all(len(v)==8 for v in groups.values())
    return groups


def load_state(seed, saved, schedule):
    head = CorrectionHead(seed).cuda()
    head.load_state_dict(saved['head'], strict=True)
    opt = optimizer(head)
    opt.load_state_dict(saved['optimizer'])
    assert object_hash(opt.state_dict()) == object_hash(saved['optimizer'])
    assert object_hash(head.state_dict()) == object_hash(saved['head'])
    assert saved['seed'] == seed and saved['next_batch'] == schedule.get(saved['step']+1)
    assert saved.get('sampler_cursor', saved['step']*8) == saved['step']*8
    for name,p in head.named_parameters():
        s = opt.state[p]
        assert int(s['step']) == saved['step'] and s['exp_avg'].shape == p.shape == s['exp_avg_sq'].shape, name
    restore_rng(saved['rng'])
    assert object_hash(rng_state()) == object_hash(saved['rng'])
    return head,opt


def persist_torch(path, blob, immutable=False):
    atomic_write(path, lambda f: torch.save(blob, f), immutable=immutable, binary=True)


def checkpoint_read(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def publish_endpoint(out, path, step):
    final = out / f'checkpoint_{step}.pth'
    if final.exists():
        assert sha256(final)==sha256(path)
    else:
        os.link(path, final)
        sync_dir(out)
    return final


def train(cache, metric, ledger, phase, label, route, seed, schedule, parent, start, end, out):
    assert end > start
    out.mkdir(parents=True, exist_ok=True)
    run = f'{label}/{seed}'
    parent_hash = sha256(parent)
    rolled = [(checkpoint_read(p), p) for p in out.glob('rolling_*.pth')]
    if rolled:
        saved, source = max(rolled, key=lambda item:item[0]['step'])
        assert (saved['phase'], saved['label'], saved['parent_sha256']) == (phase,label,parent_hash)
    else:
        saved, source = checkpoint_read(parent), parent
        assert saved['step'] == start
        saved = {**saved, 'last_event_id':None}
    current = saved['step']
    assert start <= current <= end
    ledger.reconcile(phase,run,saved)
    head,opt = load_state(seed,saved,schedule)
    if current == end:
        endpoint = publish_endpoint(out, source, end)
        csv_write(out/'training.csv', ledger.logs(phase,run))
        return endpoint
    source_hash = sha256(source)
    streak = list(saved.get('streak',[0,0])) if rolled else [0,0]
    if current == start:
        opt.zero_grad(set_to_none=True)
        desc = schedule[start+1]
        z, b, y = cache.batch(desc, route)
        if not (out/f'slot_snapshot_{start}.json').exists():
            durable_json(out/f'slot_snapshot_{start}.json', snapshot_slots(head,opt,start,z), immutable=True)
        for t in (head.first.weight,opt.state[head.first.weight]['exp_avg'],opt.state[head.first.weight]['exp_avg_sq']):
            assert not t[:,108:].any()
        if phase == 'E5_B':
            actual_loss(head, metric, cache.cal, (z,b,y,None)).backward()
            g = head.first.weight.grad
            assert all((float(g[:,108+j].norm())>0) == (slot!='zero') for j,slot in enumerate(route))
            opt.zero_grad(set_to_none=True)
            rt = cache.batch(desc,route,targets=False)
            assert torch.equal(rt[0],z) and torch.equal(rt[1],b)
        assert object_hash(rng_state()) == object_hash(saved['rng'])
        durable_json(out/'initialization.json', dict(parent_sha256=parent_hash, step=start,
                     optimizer_sha256=object_hash(opt.state_dict()), head_sha256=object_hash(head.state_dict()),
                     rng_sha256=object_hash(rng_state()), next_batch_sha256=object_hash(desc), route=route,
                     registered_parameters=sum(p.numel() for p in head.parameters())))
        del z,b,y
    head.train()
    t0 = monotonic()
    for step in range(current+1,end+1):
        desc = schedule[step]
        batch = cache.batch(desc, route)
        hashes = hash_batch(batch, desc)
        log = dict(step=step, **{('full_z_hash' if k=='z' else k+'_hash'):v for k,v in hashes.items()})
        z, b, y = batch
        opt.zero_grad(set_to_none=True)
        c = head(z)[...,3:-3,3:-3]
        pre = b+c
        raw = (pre-y).square().mean()
        perceptual = metric(pre.clamp(0,1), y, normalize=True).mean()
        loss = raw/cache.cal['M0']+.10*perceptual/cache.cal['P0']
        assert bool(torch.isfinite(loss))
        loss.backward()
        g = head.first.weight.grad[:,108:]
        for j,slot in enumerate(route):
            if slot=='zero' or step==start+1:
                assert bool(g[:,j].any()) == (slot!='zero')
        gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True))
        before = head.first.weight[:,108:].detach().clone()
        log.update(raw_mse=float(raw.detach()), lpips=float(perceptual.detach()), loss=float(loss.detach()),
                   gradient_before_clip=gn, lr=opt.param_groups[0]['lr'],
                   rain_input_rms=float(z[:,108].square().mean().sqrt()), structure_input_rms=float(z[:,109].square().mean().sqrt()))
        event = ledger.reserve(phase,run,step-1,end,source_hash,hashes['z'],start)
        opt.step()
        torch.cuda.synchronize()
        ledger.event(event,'completed')
        slots = slot_values(head,opt)
        failure = None
        for j,(name,slot) in enumerate(zip(('rain','structure'),route)):
            d = float((head.first.weight[:,108+j].detach()-before[:,j]).norm())
            slots[name]['delta_l2'] = d
            log.update({name+'_'+k:v for k,v in slots[name].items()})
            streak[j] = streak[j]+1 if d==0 and slot!='zero' else 0
            if slot=='zero' and any(slots[name][k] for k in ('weight_l2','grad_l2','delta_l2','exp_avg_l2','exp_avg_sq_l2')):
                failure = f'disabled_slot_changed: {name}'
            if slot!='zero' and (streak[j]>=10 or (step==start+1 and (d==0 or slots[name]['exp_avg_sq_l2']==0))):
                failure = f'condition_not_learning: {name}'
        snapshot = snapshot_slots(head,opt,step,z) if step-start in (1,10,100,500) else None
        path = out/f'rolling_{step%2}.pth'
        data = dict(head=head.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),next_batch=schedule.get(step+1),
                    sampler_cursor=step*8, step=step, seed=seed, phase=phase, label=label, parent_sha256=parent_hash,
                    last_event_id=event, last_batch=log, streak=streak, audit_failure=failure, slot_snapshot=snapshot)
        persist_torch(path,data)
        source_hash = sha256(path)
        ledger.event(event,'retained',log)
        if snapshot:
            durable_json(out/f'slot_snapshot_{step}.json',snapshot,immutable=True)
        if failure:
            raise ExecutionStop(failure)
        if step%50==0 or step==start+1:
            print('E5 train',phase,label,seed,step,'/',end,round(monotonic()-t0,1),'s',flush=True)
    endpoint = publish_endpoint(out,path,end)
    logrows = ledger.logs(phase,run)
    assert [r['step'] for r in logrows] == list(range(start+1,end+1))
    csv_write(out/'training.csv',logrows)
    clone,clone_opt = load_state(seed,checkpoint_read(endpoint),schedule)
    with torch.no_grad():
        assert torch.equal(clone(z),head(z))
    assert object_hash(opt.state_dict())==object_hash(clone_opt.state_dict())
    durable_json(out/'restoration.json',dict(status='pass',step=end,last_event_id=event, checkpoint_sha256=source_hash,
                 next_batch_equal=True, rng_equal=True, output_equal=True, optimizer_equal=True))
    return endpoint
