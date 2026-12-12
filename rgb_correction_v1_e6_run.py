"""Run and resume the E6-v1 matched continuation."""
import argparse
import csv
import random
import shutil
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

from rgb_correction_v1_core import ROOT, STATE, object_hash, restore_rng, rng_state, setup, sha256
from rgb_correction_v1_e4_core import OLD, load_cal, rows
from rgb_correction_v1_e5_batch_audit import actual_loss
from rgb_correction_v1_e5_decide import COMMON, compare, load_rules, read_json, record
from rgb_correction_v1_e5_ledger import ExecutionStop, atomic_write, durable_json, run_lock
from rgb_correction_v1_e5_train import CurrentCache, checkpoint_read, verify_batch
from rgb_correction_v1_e5_zero import DOC as E5_DOC, SPEC as E5_SPEC, metric_model
from rgb_correction_v1_e6_decide import extension, terminal
from rgb_correction_v1_e6_eval import evaluate
from rgb_correction_v1_e6_ledger import E6Ledger
from rgb_correction_v1_e6_train import immutable_json, restore, train

DOC = STATE.parent/'12_E6_先验充分训练与校正效用_20261204'
PROTO = DOC/'E6_protocol_spec.json'
SPEC = read_json(PROTO)
E5 = Path(SPEC['parents']['run_root'])
RUN = ROOT/'runs/rgb_correction_v1_E6_20261204'
ARCH = DOC/'E6-v1_执行归档'
T0 = OLD/'evaluation/T0/whole_per_image.csv'
SEEDS = SPEC['parents']['seeds']
ROUTES = {c:tuple(E5_SPEC['stages']['E5_B']['conditions'][c]) for c in SPEC['parents']['conditions']}
ORDER = [(c,s) for c in ROUTES for s in SEEDS]
START = SPEC['parents']['step']
PRIMARY = SPEC['formal_endpoints']['primary']
CAP = SPEC['formal_endpoints']['extension']
INTERVAL = SPEC['formal_endpoints']['interval']
PARENTS = {(c,s):E5/f'E5_B/{c}/{s}/checkpoint_{START}.pth' for c,s in ORDER}
RULES = load_rules(E5_DOC/'protocol_rules.py')


def state(title, body):
    key = f'｜RGB校正v1 E6 {title}'
    if key not in STATE.read_text():
        with STATE.open('a') as f:
            f.write(f'\n\n## {datetime.now(timezone.utc).date()}{key}\n\n{body}\n')


def table(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def lock_sources(train_rows):
    index_path = E5_DOC/'实例迁移续接_20261203/evidence_index.json'
    e5_index = {Path(r['path']):r['sha256'] for r in read_json(index_path)['files']}
    e5_lock = read_json(E5/'source_lock.json')
    auth = E5/'E5_0/instance_change_authorization.json'
    inherited = {Path(r['path']):r['sha256'] for r in e5_lock['verified_inherited_and_parents']}
    inherited[T0] = e5_lock['additional_fingerprints'][str(T0)]
    inherited[E5_DOC/'protocol_spec.json'] = e5_lock['additional_fingerprints'][str(E5_DOC/'protocol_spec.json')]
    inherited[E5_DOC/'protocol_rules.py'] = e5_lock['additional_fingerprints'][str(E5_DOC/'protocol_rules.py')]
    old_sampling = read_json(E5/'E5_0/sampling_and_parent_state.json')
    schedules, parents, sampling = {}, {}, {}
    for seed in SEEDS:
        p = E5/f'sampling/{seed}_10500.csv'
        inherited[p] = old_sampling[str(seed)]['sampling_sha256']
        prior = table(p)
        assert len(prior)==START*8
        rng = random.Random(seed)
        schedule = {}
        for step in range(1,CAP+2):
            batch = []
            for item in range(8):
                row = train_rows[rng.randrange(len(train_rows))]
                h,w = row['input']['height'],row['input']['width']
                desc = dict(sample_id=row['sample_id'],y=rng.randint(3,h-131),x=rng.randint(3,w-131))
                if step<=START:
                    assert prior[(step-1)*8+item] == {k:str(v) for k,v in dict(step=step,item=item,**desc).items()}
                batch.append(desc)
            schedule[step] = batch
        schedules[seed] = schedule
        future = RUN/f'sampling/{seed}_10501_{CAP+1}.csv'
        def write(f):
            writer = csv.DictWriter(f,fieldnames=['step','item','sample_id','y','x'])
            writer.writeheader()
            for step in range(START+1,CAP+2):
                writer.writerows(dict(step=step,item=i,**desc) for i,desc in enumerate(schedule[step]))
        if not future.exists():
            atomic_write(future,write,immutable=True)
        saved_rows = table(future)
        assert len(saved_rows)==(CAP+1-START)*8
        assert all(r=={k:str(v) for k,v in dict(step=step,item=i,**desc).items()}
                   for r,(step,i,desc) in zip(saved_rows, ((t,i,d) for t in range(START+1,CAP+2) for i,d in enumerate(schedule[t]))))
        sampling[str(seed)] = dict(prefix_rows=len(prior),future_rows=len(saved_rows),sha256=sha256(future),
                                   next_batch=schedule[START+1], next_batch_hash=object_hash(schedule[START+1]))
    for c,s in ORDER:
        p = PARENTS[c,s]
        initialization = p.parent/'initialization.json'
        restoration = p.parent/'restoration.json'
        base = E5/f'E5_A/0/{s}/checkpoint_10000.pth'
        ev = E5/f'evaluation/E5_B/{c}/{s}/{START}'
        for f in (p,initialization,restoration,base,ev/'summary.json',ev/'whole_per_image.csv'):
            inherited[f] = e5_index[f]
        saved = checkpoint_read(p)
        assert (saved['phase'],saved['label'],saved['seed'],saved['step'],saved['sampler_cursor'],saved['next_batch']) == ('E5_B',c,s,START,START*8,None)
        assert saved['audit_failure'] is None
        assert saved['parent_sha256']==e5_index[base]==read_json(initialization)['parent_sha256']
        assert read_json(restoration)['status']=='pass' and read_json(restoration)['checkpoint_sha256']==e5_index[p]
        ev_summary = read_json(ev/'summary.json')
        assert ev_summary['checkpoint_sha256']==e5_index[p] and set(ev_summary['usage'])==set(c.lower().replace('0',''))
        parents[f'{c}/{s}'] = dict(path=str(p),checkpoint_sha256=e5_index[p],parent_sha256=saved['parent_sha256'],
              head_sha256=object_hash(saved['head']),adamw_sha256=object_hash(saved['optimizer']),rng_sha256=object_hash(saved['rng']),
              options=[{k:v for k,v in g.items() if k!='params'} for g in saved['optimizer']['param_groups']],
              saved_next_batch=None,cursor=saved['sampler_cursor'],next_batch_derived=sampling[str(s)]['next_batch_hash'],
              baseline_usage=ev_summary['usage'])
    assert read_json(auth)['accepted_difference']=='historical_model_output_hashes_after_instance_change'
    for p,h in inherited.items():
        if sha256(p)!=h:
            raise ExecutionStop(f'locked source changed: {p}')
    src = Path(__file__).parent
    snapshots = {str(p):sha256(p) for p in [*DOC.glob('*.md'),PROTO,index_path,auth,
                 *src.glob('rgb_correction_v1_e6_*.py'), *src.glob('rgb_correction_v1_e5_*.py'),
                 *src.glob('rgb_correction_v1_e4_*.py'),src/'rgb_correction_v1_core.py',src/'rgb_correction_v1_evaluate.py']}
    immutable_json(RUN/'source_lock.json',dict(sources={str(p):h for p,h in inherited.items()},
                   frozen_before_updates=snapshots,parents=parents,sampling=sampling,order=ORDER,sealed_test_pixels_read=0))
    return schedules


def preflight(cache, metric, schedules, ledger):
    audit = {}
    for c,s in ORDER:
        p = PARENTS[c,s]
        blob = checkpoint_read(p)
        head,opt = restore(s,blob,schedules[s])
        desc = schedules[s][START+1]
        hashes = verify_batch(cache,head,metric,desc,ROUTES[c],(s,START+1))
        batch = cache.batch(desc,ROUTES[c])
        loss = actual_loss(head,metric,cache.cal,(*batch,None))
        assert torch.isfinite(loss)
        loss.backward()
        norms = [float(head.first.weight.grad[:,108+j].norm()) for j in range(2)]
        assert all((v>0)==(slot!='zero') for v,slot in zip(norms,ROUTES[c]))
        assert object_hash(rng_state())==object_hash(blob['rng'])
        assert all(p.grad is None for model in (cache.model,cache.rain,cache.structure,metric) for p in model.parameters())
        opt.zero_grad(set_to_none=True)
        audit[f'{c}/{s}'] = dict(hashes=hashes,slot_gradient_l2=norms,loss=float(loss.detach()))
        assert all(hashes[k]==audit[f'0/{s}']['hashes'][k] for k in ('z_first108','B','Y','descriptors'))
    assert cache.frozen_hashes()==cache.frozen_initial
    immutable_json(RUN/'E6_0/admission.json',dict(status='pass',optimizer_updates=0,routes=audit,sealed_test_pixels_read=0))
    state('E6-0 放行','- 核对 12 个 E5-B step10500 正式父文件与归档 SHA256；完整恢复 head、AdamW、RNG 与采样游标。原 `next_batch=None` 因旧采样表结束，逐条验证 252,000 条前缀后，按原规则锁定续接首批，不改父文件。\n- 12 个实际 step10501 批验证了配对输入、原损失与活动槽梯度。零优化器更新，封存测试像素读取 0。')


def eval_route(cache,metric,dev,head,c,s,step,checkpoint):
    out = RUN/f'evaluation/E6/{c}/{s}/{step}'
    zero = RUN/f'evaluation/E6/0/{s}/{step}' if c!='0' else None
    evaluate(cache,head,metric,dev,out,c,ROUTES[c],sha256(checkpoint),zero)
    p = out/'whole_per_image.csv'
    if zero:
        z = {r['sample_id']:r for r in table(zero/'whole_per_image.csv')}
        assert all(all(r[k]==z[r['sample_id']][k] for k in ('shared_hash','B_hash')) for r in table(p))
    comparison = compare(p,T0,E5_SPEC)
    return dict(comparison=comparison,quality=RULES.joint_quality(record(step,comparison),E5_SPEC),
                csv_sha256=sha256(p),checkpoint_sha256=sha256(checkpoint))


def train_pairing(step):
    for seed in SEEDS:
        base = table(RUN/f'E6/0/{seed}/training_{step}.csv')
        assert len(base)==INTERVAL
        for c in ROUTES:
            data = table(RUN/f'E6/{c}/{seed}/training_{step}.csv')
            assert len(data)==INTERVAL and all(all(a[k]==b[k] for k in ('step',*COMMON)) for a,b in zip(base,data))


def drive(prepare_only):
    setup(20261204)
    train_rows,dev = rows()
    schedules = lock_sources(train_rows)
    assert all(SPEC['quality_guards'][k]==v for k,v in zip(
        ('lpips_relative_max','psnr_delta_min','ssim_delta_min','mse_relative_max'),
        (E5_SPEC['joint_quality'][k] for k in ('LPIPS_ratio_minus_one_max','PSNR_delta_min','SSIM_delta_min','MSE_ratio_minus_one_max'))))
    metric = metric_model()
    assert object_hash(metric.state_dict())==read_json(E5/'source_lock.json')['lpips_model_state_hash']
    ledger = E6Ledger(RUN/'ledger.sqlite3',SPEC,None)
    cache = CurrentCache(train_rows,dev,load_cal())
    if not (RUN/'E6_0/admission.json').exists():
        preflight(cache,metric,schedules,ledger)
    if prepare_only:
        return
    original_rng = rng_state()
    cache.warm(dev,train_rows,RUN/'E6_0')
    restore_rng(original_rng)
    history = {}
    cap = PRIMARY
    for step in range(START+INTERVAL,CAP+1,INTERVAL):
        if step>cap:
            raise ExecutionStop('extension lacks a persisted authorization')
        path = RUN/f'observations/{step}.json'
        if path.exists():
            observation = read_json(path)
            for run,ep in observation['endpoints'].items():
                assert sha256(RUN/f'evaluation/E6/{run}/{step}/whole_per_image.csv')==ep['csv_sha256']
                assert sha256(RUN/f'E6/{run}/checkpoint_{step}.pth')==ep['checkpoint_sha256']
        else:
            observation = dict(step=step,endpoints={})
            for c,s in ORDER:
                base = RUN/f'E6/{c}/{s}'
                parent = PARENTS[c,s]
                previous = parent if step==START+INTERVAL else base/f'checkpoint_{step-INTERVAL}.pth'
                checkpoint = train(cache,metric,ledger,c,ROUTES[c],s,schedules[s],parent,previous,step,cap,base)
                head,_ = restore(s,checkpoint_read(checkpoint),schedules[s])
                ep = eval_route(cache,metric,dev,head,c,s,step,checkpoint)
                observation['endpoints'][f'{c}/{s}'] = ep
                if not ep['quality']['point_pass']:
                    break
            observation['point_pass'] = all(ep['quality']['point_pass'] for ep in observation['endpoints'].values())
            if observation['point_pass']:
                assert len(observation['endpoints'])==12
                train_pairing(step)
                assert ledger.counts()['charged_updates']==12*(step-START)
            observation['interval_pass'] = len(observation['endpoints'])==12 and all(ep['quality']['interval_pass'] for ep in observation['endpoints'].values())
            observation['ledger'] = ledger.counts()
            immutable_json(path,observation)
        history[step] = observation
        status = 'continue' if observation['point_pass'] else 'point_guard_failure'
        result = {}
        if status=='continue' and step in (PRIMARY,CAP):
            result = terminal(RUN,E5,step,observation,E5_SPEC,SPEC,ROUTES,SEEDS)
            if step==PRIMARY:
                status, evidence = extension(history,result,SPEC)
                result['extension_evidence'] = evidence
                if status=='extend_all':
                    cap = CAP
            else:
                status = 'eligible_at_20000' if result['eligible'] else 'no_eligible_at_20000'
        receipt = dict(status=status,step=step,observation_sha256=sha256(path),ledger=observation['ledger'],
                       result=result,sealed_test_pixels_read=0)
        immutable_json(RUN/f'decisions/{step}.json',receipt)
        durable_json(RUN/'progress.json',receipt)
        state(f'step{step} 观察',f'- 状态 `{status}`；已评价 {len(observation["endpoints"])} / 12 路，T0 点值通过={observation["point_pass"]}，区间全部通过={observation["interval_pass"]}，计费更新 {observation["ledger"]["charged_updates"]}。')
        if status not in ('continue','extend_all'):
            immutable_json(RUN/'execution_result.json',receipt)
            return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    RUN.mkdir(parents=True,exist_ok=True)
    with run_lock(RUN):
        try:
            drive(args.prepare_only)
        except Exception as exc:
            durable_json(RUN/'runtime_failure.json',dict(error=str(exc),traceback=traceback.format_exc()))
            raise


if __name__=='__main__':
    main()
