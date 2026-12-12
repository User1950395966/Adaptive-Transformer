"""Run the authorized E5 continuation with durable synchronized decisions."""
import argparse
import json
import random
import shutil
import traceback
from datetime import datetime, timezone
from pathlib import Path

import torch

from rgb_correction_v1_core import STATE, digest, object_hash, restore_rng, rng_state, setup, sha256
from rgb_correction_v1_e4_core import E4, OLD, load_cal, rows
from rgb_correction_v1_e5_decide import compare, image_table, load_rules, prior_decision, read_json, record, replay_barrier
from rgb_correction_v1_e5_eval import evaluate
from rgb_correction_v1_e5_ledger import ExecutionStop, Ledger, durable_json, run_lock
from rgb_correction_v1_e5_train import CurrentCache, checkpoint_read, load_schedule, load_state, train, verify_batch
from rgb_correction_v1_e5_zero import DOC, RUN, SEEDS, SPEC, TOL, ZERO, metric_model, read_csv

RESUME = ZERO/'authorized_instance_transition'
T0 = OLD/'evaluation/T0/whole_per_image.csv'
STAGE_A = RUN/'E5_A'
STAGE_B = RUN/'E5_B'
PARENTS = {s:Path(SPEC['parents'][str(s)]['path']) for s in SEEDS}
ROUTES = {c:tuple(v) for c,v in SPEC['stages']['E5_B']['conditions'].items()}


def project_state(title, content):
    key = f'｜RGB校正v1 E5 {title}'
    if key not in STATE.read_text():
        with STATE.open('a') as f:
            f.write(f'\n\n## {datetime.now(timezone.utc).date()}{key}\n\n{content}\n')


def source_gate(metric):
    authority = read_json(ZERO/'instance_change_authorization.json')
    assert authority['accepted_difference']=='historical_model_output_hashes_after_instance_change'
    src = read_json(RUN/'source_lock.json')
    for entry in src['verified_inherited_and_parents']:
        assert sha256(Path(entry['path'])) == entry['sha256'], entry['path']
    assert object_hash(metric.state_dict()) == src['lpips_model_state_hash']
    for p,h in src['additional_fingerprints'].items():
        if Path(p).name == 'README.md':
            continue
        assert sha256(Path(p)) == h, p
    assert not any(any(s['tolerance_failures'].values()) for s in read_json(ZERO/'parent_reproduction.json')['by_seed'].values())
    prev = read_json(ZERO/'actual_step5001.json')
    assert prev['status']=='diagnostic_pass' and prev['route_loss_checks']==12
    environment = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cudnn=torch.backends.cudnn.version(),
                       tf32=[torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32])
    return environment


def evaluate_at(cache, metric, dev, seed, step, schedule, checkpoint, phase='E5_A', label='0'):
    out = RUN/'evaluation'/phase/label/str(seed)/str(step)
    orig_rng = rng_state()
    try:
        blob = checkpoint_read(checkpoint)
        assert blob['step'] == step
        head, _ = load_state(seed,blob,schedule)
        b0 = RUN/'evaluation/E5_B/0'/str(seed)/str(step) if phase=='E5_B' and label!='0' else None
        evaluate(cache,head,metric,dev,out,label,ROUTES[label],sha256(checkpoint),b0)
        return out/'whole_per_image.csv'
    finally:
        restore_rng(orig_rng)


def verify_start(seed, primary):
    old = E4/f'evaluation/E4_A/0/{seed}/5000/whole_per_image.csv'
    a,b = image_table(primary),image_table(old)
    assert a.keys()==b.keys()
    maxima = dict.fromkeys(TOL,0.)
    for sid, (scene, *vals) in a.items():
        ref_scene, *ref = b[sid]
        assert scene==ref_scene
        for m,v,r in zip(TOL,vals,ref):
            maxima[m]=max(maxima[m],abs(v-r))
    assert all(maxima[m]<=limit for m,limit in TOL.items()), (seed,maxima)
    historical = {r['sample_id']:r['output_sha256'] for r in read_csv(old)}
    retained = {r['sample_id']:r['output_sha256'] for r in read_csv(primary)}
    return dict(seed=seed, images=len(a), maxima=maxima, limits=TOL, output_hash_matches=sum(v==historical[k] for k,v in retained.items()))


def receipt(step, cache, metric, dev, schedules, ledger, rules, order):
    folder = STAGE_A/'observations'/str(step)
    opening = folder/'observation_decision.json'
    if opening.exists():
        saved = read_json(opening)
        if saved.get('partial_round'):
            return saved
        assert all(sha256(Path(k))==v for k,v in saved['input_sha256'].items())
        rebuilt = replay_barrier(RUN,T0,step,SPEC,rules)
        assert json.loads(json.dumps(rebuilt)) == {k:saved[k] for k in rebuilt}
        return saved
    if step>5000:
        prior = read_json(STAGE_A/'observations'/str(step-500)/'observation_decision.json')
        assert prior['decision']['status']=='continue' and prior['decision']['next_observation']==step
    checks, hashes = [], {str(T0):sha256(T0)}
    for seed in order:
        parent = PARENTS[seed]
        if step>5000:
            out = STAGE_A/'0'/str(seed)
            ckpt = out/f'checkpoint_{step}.pth'
            if not ckpt.exists():
                ckpt = train(cache,metric,ledger,'E5_A','0',ROUTES['0'],seed,schedules[seed],parent,5000,step,out)
            parent = ckpt
        p = evaluate_at(cache,metric,dev,seed,step,schedules[seed],parent)
        if step==5000:
            checks.append(verify_start(seed,p))
        v = compare(p,T0,SPEC)
        q = rules.joint_quality(record(step,v),SPEC)
        hashes[str(p)] = sha256(p)
        print('E5 observation quality',seed,step,q['point_pass'],q['joint_pass'],flush=True)
        if not q['point_pass']:
            result = dict(step=step,partial_round=True,input_sha256=hashes,failed_seed=seed,quality=q,against_T0=v,
                          decision=dict(status='point_guard_failure',base_step=None,prior_allowed=False))
            durable_json(opening,result,immutable=True)
            return result
    if checks:
        durable_json(RESUME/'current_instance_parent_reproduction.json',checks)
    computed = replay_barrier(RUN,T0,step,SPEC,rules)
    computed['input_sha256'] = hashes
    computed['budget_at_barrier'] = ledger.counts('E5_A')
    durable_json(opening,computed,immutable=True)
    print('E5 barrier',step,computed['decision'],flush=True)
    return computed


def publish(stage, status, ledger):
    durable_json(RUN/stage/'status.json', {**status, **ledger.counts(stage)})


def drive(prepare_only=False):
    setup(20261203)
    RESUME.mkdir(exist_ok=True)
    metric = metric_model()
    env = source_gate(metric)
    train_rows,dev = rows()
    cache = CurrentCache(train_rows,dev,load_cal())
    old_schedules = read_json(ZERO/'sampling_and_parent_state.json')
    schedules = {s:load_schedule(RUN/f'sampling/{s}_10500.csv',old_schedules[str(s)]['sampling_sha256']) for s in SEEDS}
    rules = load_rules(DOC/'protocol_rules.py')
    ledger = Ledger(RUN/'optimizer_ledger.sqlite3',SPEC,rules)
    rng = random.Random(SPEC['sampling']['run_order_seed'])
    a_order = list(SEEDS); rng.shuffle(a_order)
    b_order = [(s,'0') for s in SEEDS]; rng.shuffle(b_order)
    others = [(s,c) for s in SEEDS for c in ('R','S','RS')]; rng.shuffle(others)
    b_order += others
    orders = dict(A=a_order,B=b_order,seed=SPEC['sampling']['run_order_seed'])
    frozen_order=RESUME/'run_order.json'
    if frozen_order.exists():
        assert read_json(frozen_order)==json.loads(json.dumps(orders))
    else:
        durable_json(frozen_order,orders,immutable=True)
    warm_rng = rng_state()
    cache.warm(dev,train_rows,RESUME)
    restore_rng(warm_rng)
    for seed in SEEDS:
        blob = checkpoint_read(PARENTS[seed]); head,_ = load_state(seed,blob,schedules[seed])
        for route in ROUTES.values():
            verify_batch(cache,head,metric,schedules[seed][5001],route,(seed,5001))
        assert object_hash(rng_state()) == object_hash(blob['rng'])
    baseline = receipt(5000, cache, metric, dev, schedules, ledger, rules, a_order)
    if baseline['decision']['status']!='continue':
        publish('E5_A',baseline['decision'],ledger)
        return baseline['decision']
    durable_json(RESUME/'admission.json', dict(status='pass_authorized_instance_change', environment=env,
                 sample_count=1800, seed_route_equivalence_checks=12, optimizer_updates_in_preflight=0))
    project_state('实例迁移后预检放行', '- 用户授权沿用原数据和 checkpoint，跨实例历史输出 hash 差异单独留档；三 seed 的 step5000 在当前实例复评，四项指标均在原容差内，并通过起点质量点值护栏。\n- 冻结来源 SHA256、采样、账本、检查点和同步观察屏障继续执行。')
    if prepare_only:
        return dict(status='ready_for_training')
    publish('E5_A',dict(status='running'),ledger)
    for step in SPEC['observation']['new_steps']:
        observation = receipt(step,cache,metric,dev,schedules,ledger,rules,a_order)
        decision = observation['decision']
        if decision['status']!='continue':
            break
    else:
        raise RuntimeError('No terminal A decision')
    g=decision['base_step']
    parents = {s:STAGE_A/'0'/str(s)/f'checkpoint_{g}.pth' for s in SEEDS} if decision['prior_allowed'] else {}
    selected = {str(s):dict(path=str(p),sha256=sha256(p),step=g) for s,p in parents.items()}
    publish('E5_A',{**decision,'parents':selected},ledger)
    project_state('E5-A 判定',f'- 判定 `{decision["status"]}`，共同基座 step={g}，计费更新 {ledger.counts("E5_A")["charged_updates"]}。')
    if not decision['prior_allowed']:
        publish('E5_B',dict(status='not_executed',reason=decision['status']),ledger)
        return decision
    publish('E5_B',dict(status='running',base_step=g),ledger)
    for seed,label in b_order:
        out = STAGE_B/label/str(seed)
        ckpt = out/f'checkpoint_{g+500}.pth'
        if not ckpt.exists():
            ckpt = train(cache,metric,ledger,'E5_B',label,ROUTES[label],seed,schedules[seed],parents[seed],g,g+500,out)
        evaluate_at(cache,metric,dev,seed,g+500,schedules[seed],ckpt,'E5_B',label)
    d = prior_decision(RUN,T0,g,SPEC,rules)
    durable_json(STAGE_B/'decision.json',d)
    publish('E5_B',dict(status=d['status'],eligible=d['eligible'],base_step=g),ledger)
    project_state('E5-B 固定端点判定', f'- G={g}，12 个固定端点复验结束，判定 `{d["status"]}`，候选 {d["eligible"]}。未执行 E5-C。')
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    with run_lock(RUN):
        try:
            result = drive(args.prepare_only)
            durable_json(RUN/'execution_result.json',result)
        except Exception as err:
            durable_json(RUN/'runtime_exception.json',dict(error=str(err),traceback=traceback.format_exc()))
            if isinstance(err,ExecutionStop):
                project_state('工程停止',f'- `{err}`。保留原计费与 checkpoint，未用其他阶段预算补足。')
            raise


if __name__=='__main__':
    main()
