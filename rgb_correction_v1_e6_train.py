"""Restore and extend a single E6 trajectory without replaying updates."""
import csv
from time import monotonic

import torch

from rgb_correction_v1_core import object_hash, rng_state, sha256
from rgb_correction_v1_e4_train import slot_values, snapshot_slots
from rgb_correction_v1_e5_ledger import ExecutionStop, atomic_write, durable_json
from rgb_correction_v1_e5_train import checkpoint_read, hash_batch, load_state, persist_torch, publish_endpoint


def restore(seed, blob, schedule):
    if blob['step'] == 10500:
        assert blob['phase'] == 'E5_B' and blob['next_batch'] is None and blob['sampler_cursor'] == 84000
        blob = {**blob, 'next_batch': schedule[10501]}
    return load_state(seed, blob, schedule)


def immutable_json(path, value):
    import json
    if path.exists():
        assert json.loads(path.read_text()) == json.loads(json.dumps(value))
    else:
        durable_json(path, value, immutable=True)


def train(cache, metric, ledger, label, route, seed, schedule, origin, previous, end, cap, out):
    out.mkdir(parents=True, exist_ok=True)
    run = f'{label}/{seed}'
    floor = end-500
    origin_hash = sha256(origin)
    final = out/f'checkpoint_{end}.pth'
    rolling = [(checkpoint_read(p), p) for p in out.glob('rolling_*.pth')]
    blob, source = (checkpoint_read(final), final) if final.exists() else max(
        [(checkpoint_read(previous), previous), *rolling], key=lambda pair: pair[0]['step'])
    current = blob['step']
    if current > 10500:
        assert (blob['phase'], blob['label'],blob['seed'],blob['parent_sha256']) == ('E6',label,seed,origin_hash)
        if blob.get('audit_failure'):
            raise ExecutionStop(blob['audit_failure'])
    ledger.admit(run, floor, current, end, cap, blob)
    head, opt = restore(seed, blob, schedule)
    head.train()
    source_hash = sha256(source)
    streak = list(blob.get('streak', [0,0]))
    started = monotonic()
    for step in range(current+1,end+1):
        desc = schedule[step]
        z,b,y = cache.batch(desc,route)
        hashes = hash_batch((z,b,y),desc)
        log = {'step':step, **{('full_z_hash' if k=='z' else k+'_hash'): v for k,v in hashes.items()}}
        opt.zero_grad(set_to_none=True)
        pre = b+head(z)[...,3:-3,3:-3]
        raw = (pre-y).square().mean()
        lp = metric(pre.clamp(0,1),y,normalize=True).mean()
        loss = raw/cache.cal['M0']+.10*lp/cache.cal['P0']
        assert torch.isfinite(loss)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(head.parameters(),1.,error_if_nonfinite=True))
        before = head.first.weight[:,108:].detach().clone()
        log.update(raw_mse=float(raw.detach()),lpips=float(lp.detach()),loss=float(loss.detach()),gradient_before_clip=gn,
                   rain_input_rms=float(z[:,108].square().mean().sqrt()),structure_input_rms=float(z[:,109].square().mean().sqrt()))
        key = ledger.charge(run,step,source_hash,hashes['z'])
        opt.step()
        torch.cuda.synchronize()
        ledger.event(key,'completed')
        failure = None
        for j,(name,values) in enumerate(slot_values(head,opt).items()):
            values['delta_l2'] = float((head.first.weight[:,108+j].detach()-before[:,j]).norm())
            log.update({name+'_'+k:v for k,v in values.items()})
            streak[j] = streak[j]+1 if route[j]!='zero' and values['delta_l2']==0 else 0
            if route[j]=='zero' and any(values[k] for k in ('weight_l2','grad_l2','delta_l2','exp_avg_l2','exp_avg_sq_l2')):
                failure = f'disabled_slot_changed:{name}'
            if route[j]!='zero' and (streak[j]>=10 or (step==10501 and not all(values[k]>0 for k in ('grad_l2','delta_l2','exp_avg_sq_l2')))):
                failure = f'condition_not_learning:{name}'
        source = out/f'rolling_{step%2}.pth'
        persist_torch(source,dict(head=head.state_dict(),optimizer=opt.state_dict(),rng=rng_state(),next_batch=schedule[step+1],
                      sampler_cursor=step*8,step=step,seed=seed,phase='E6',label=label,parent_sha256=origin_hash,
                      last_event_id=key,last_batch=log,audit_failure=failure,streak=streak,
                      slot_snapshot=snapshot_slots(head,opt,step,z) if step==end else None))
        source_hash = sha256(source)
        ledger.event(key,'retained',log)
        if failure:
            raise ExecutionStop(failure)
        if step%50==0 or step==10501:
            print(f'E6 train {run} step {step}/{end}, {monotonic()-started:.1f}s',flush=True)
    endpoint = publish_endpoint(out,source,end)
    saved = checkpoint_read(endpoint)
    clone, clone_opt = restore(seed,saved,schedule)
    probe,*_ = cache.batch(schedule[end],route,targets=False)
    with torch.no_grad():
        assert torch.equal(clone(probe),head(probe))
    assert object_hash(clone_opt.state_dict())==object_hash(opt.state_dict())
    rows = ledger.logs('E6',run)[floor-10500:end-10500]
    assert [r['step'] for r in rows] == list(range(floor+1,end+1))
    def write_rows(f):
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    atomic_write(out/f'training_{end}.csv',write_rows)
    immutable_json(out/f'restoration_{end}.json',dict(status='pass',step=end, checkpoint_sha256=sha256(endpoint),
                   head_sha256=object_hash(saved['head']),optimizer_sha256=object_hash(saved['optimizer']),
                   rng_sha256=object_hash(saved['rng']),next_batch_sha256=object_hash(saved['next_batch']),
                   sampler_cursor=saved['sampler_cursor'],slot_snapshot=saved['slot_snapshot'],last_batch=saved['last_batch'],
                   output_equal=True))
    return endpoint
