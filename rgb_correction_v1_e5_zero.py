"""Read-only E4 lineage verification and E5 zero-update reproduction."""
import csv
import fcntl
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import lpips
import numpy as np
import torch

from rgb_correction_v1_core import (
    ROOT, csv_write, digest, image, object_hash, restore_rng, rng_state, setup, sha256, write_json,
)
from rgb_correction_v1_e0 import metric_model
from rgb_correction_v1_e4_core import E4, OLD, E4Cache, load_cal, parent_state, rows
from rgb_correction_v1_evaluate import score_rgb

DOC = Path('/root/autodl-fs/adaptive_transformer/11_RGB校正_v1/E5_LPIPS平台与固定预算基座_20261203')
SPEC = json.loads((DOC / 'protocol_spec.json').read_text())
RUN = Path(SPEC['run_root'])
ZERO = RUN / 'E5_0'
SEEDS = SPEC['seeds']
TOL = {'lpips': 1e-7, 'psnr': 1e-5, 'ssim': 1e-7, 'mse': 1e-9}


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def lock_sources(metric):
    authority = Path(SPEC['source_lock_parent'])
    inherited = json.loads(authority.read_text())
    locked = {r['path']: r['expected'] for r in inherited['checks']}
    for ref in [*SPEC['parents'].values(), SPEC['calibration']]:
        locked[ref['path']] = ref['sha256']
    index_path = E4 / 'evidence_index.json'
    index = json.loads(index_path.read_text())
    files = {r['path']: r['sha256'] for r in index['files']}
    for seed in SEEDS:
        for path in [f'sampling/{seed}_2000.csv', f'E4_A/0/{seed}/optimizer_mapping.json',
                     f'evaluation/E4_A/0/{seed}/5000/whole_per_image.csv']:
            locked[str(E4 / path)] = files[path]
    checks = []
    for name, expected in sorted(locked.items()):
        actual = sha256(Path(name))
        if actual != expected:
            raise RuntimeError(f'Locked source changed: {name}: {actual} != {expected}')
        checks.append({'path': name, 'sha256': actual})
    sources = [authority, index_path, OLD / 'evaluation/T0/whole_per_image.csv',
               OLD / 'cache_metadata.json', OLD / 'sources.json',
               Path(torch.hub.get_dir()) / 'checkpoints/alexnet-owt-7be5be79.pth',
               Path(lpips.__file__).parent / 'weights/v0.1/alex.pth']
    snapshots = ZERO / 'source_snapshot'
    snapshots.mkdir(exist_ok=True)
    scripts = sorted(Path(__file__).resolve().parent.glob('*.py'))
    docs = [DOC / name for name in ('README.md', 'protocol_spec.json', 'protocol_rules.py',
            'test_protocol_rules.py', '判定边界示例.json', '定稿核验_20261203.json',
            '执行清单_RGB校正_v1_E5_20261203.md')]
    for src in [*scripts, *docs]:
        dst = snapshots / src.name
        if dst.exists() and sha256(dst) != sha256(src):
            raise RuntimeError(f'Snapshot changed: {src}')
        if not dst.exists():
            shutil.copy2(src, dst)
    write_json(RUN / 'source_lock.json', {
        'verified_inherited_and_parents': checks, 'additional_fingerprints': {
            str(p): sha256(p) for p in sources + scripts + docs},
        'lpips_model_state_hash': object_hash(metric.state_dict()), 'sealed_test_pixels_read': 0,
        'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
        'cudnn': torch.backends.cudnn.version(), 'python': sys.version,
    })


def schedules_and_states(train):
    reports = {}
    heads = {}
    for seed in SEEDS:
        rng = random.Random(seed)
        schedule = []
        for step in range(1, SPEC['sampling']['extend_global_steps'] + 1):
            for item in range(8):
                row = train[rng.randrange(len(train))]
                h, w = row['input']['height'], row['input']['width']
                schedule.append(dict(step=step, item=item, sample_id=row['sample_id'],
                                     y=rng.randint(3, h-131), x=rng.randint(3, w-131)))
        prior = read_csv(E4 / 'sampling' / f'{seed}_2000.csv')
        assert len(prior) == 48000
        assert all({k: str(v) for k, v in a.items()} == b for a, b in zip(schedule, prior))
        dest = RUN / 'sampling' / f'{seed}_10500.csv'
        csv_write(dest, schedule)
        parent = SPEC['parents'][str(seed)]
        saved, head, opt, mapping = parent_state(seed, Path(parent['path']))
        desc = [{k: v for k, v in r.items() if k not in ('step', 'item')} for r in schedule[40000:40008]]
        assert saved['step'] == 5000 and saved['seed'] == seed and saved['next_batch'] == desc
        old = json.loads((E4 / f'E4_A/0/{seed}/optimizer_mapping.json').read_text())
        fields = ('name', 'state_id', 'shape', 'dtype')
        assert [tuple(r[k] for k in fields) for r in mapping] == [tuple(r[k] for k in fields) for r in old['mapping']]
        options = [{k: v for k, v in g.items() if k != 'params'} for g in opt.param_groups]
        assert json.loads(json.dumps(options)) == old['all_options']
        assert sum(p.numel() for p in head.parameters() if p.requires_grad) == 22915
        reports[str(seed)] = dict(prefix_rows=len(prior), total_rows=len(schedule), sampling_sha256=sha256(dest),
                                  next_step=5001, next_batch=desc, global_step=saved['step'], sampler_cursor=40000,
                                  adam_mapping=mapping, options=options, rng_hash=object_hash(rng_state()),
                                  parent_sha256=parent['sha256'], optimizer_sha256=object_hash(opt.state_dict()))
        heads[seed] = head
    write_json(ZERO / 'sampling_and_parent_state.json', reports)
    return heads


def reproduce(cache, heads, dev, metric):
    expected = {s: {r['sample_id']: r for r in read_csv(E4 / f'evaluation/E4_A/0/{s}/5000/whole_per_image.csv')}
                for s in SEEDS}
    assert all(len(v) == 180 and set(v) == {r['sample_id'] for r in dev} for v in expected.values())
    checks = []
    training_rng = rng_state()
    try:
        for i, row in enumerate(dev):
            sid = row['sample_id']
            # Preserve the old cache metadata separately. This instance can measure
            # cross-device differences and is never passed to a training driver.
            locked_meta = cache.meta.pop(sid, None)
            assert locked_meta is not None
            with torch.no_grad():
                z, b, hashes = cache.aligned(row, ('zero', 'zero'))
                outputs = {}
                for seed, head in heads.items():
                    c = head.eval()(z)
                    pre = b + c
                    outputs[seed] = (c[0].cpu().numpy(), pre[0].cpu().numpy(), pre.clamp(0, 1))
                target = image(row, 'gt').cuda()
                yy = target[0].cpu().numpy()
                for seed, (c, pre, pred) in outputs.items():
                    pp = pred[0].cpu().numpy()
                    old = expected[seed][sid]
                    scores = score_rgb(pp, yy, pre)
                    scores['lpips'] = float(metric(pred, target, normalize=True).mean())
                    errors = {k: abs(scores[k] - float(old[k])) for k in TOL}
                    checks.append(dict(seed=seed, step=5000, sample_id=sid, scene_id=row['scene_id'],
                        output_sha256=digest(pp), expected_output_sha256=old['output_sha256'],
                        output_hash_match=digest(pp) == old['output_sha256'],
                        correction_hash_match=digest(c) == old['c_sha256'],
                        B_hash_match=hashes['B'] == old['B_hash'] == locked_meta['B_sha256'],
                        X_hash_match=cache.meta[sid]['X_sha256'] == locked_meta['X_sha256'],
                        shared_hash_match=hashes['shared'] == old['shared_hash'],
                        **{k: scores[k] for k in TOL}, **{k + '_abs_error': d for k, d in errors.items()}))
            if (i+1) % 30 == 0:
                print('E5 parent reproduction', len(checks), '/540', flush=True)
    finally:
        restore_rng(training_rng)
        csv_write(ZERO / 'parent_reproduction.csv', checks)
    assert len(checks) == 540
    by_seed = {}
    for seed in SEEDS:
        records = [r for r in checks if r['seed'] == seed]
        by_seed[str(seed)] = {
            'counts': dict(Counter(k for r in records for k in r if k.endswith('_hash_match') and not r[k])),
            'max_abs_errors': {k: max(r[k + '_abs_error'] for r in records) for k in TOL},
            'tolerance_failures': {k: sum(r[k + '_abs_error'] > tol for r in records) for k, tol in TOL.items()},
        }
    passed = all(not b['counts'] and not any(b['tolerance_failures'].values()) for b in by_seed.values())
    result = dict(status='pass' if passed else 'parent_reproduction_failed', compared_outputs=len(checks),
                  tolerances=TOL, by_seed=by_seed, optimizer_updates=0, sealed_test_pixels_read=0)
    write_json(ZERO / 'parent_reproduction.json', result)
    print(json.dumps(result), flush=True)
    return passed


def main():
    ZERO.mkdir(parents=True, exist_ok=True)
    with (RUN / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        setup(20261203)
        metric = metric_model()
        lock_sources(metric)
        train, dev = rows()
        heads = schedules_and_states(train)
        cache = E4Cache(train, dev, load_cal())
        if not reproduce(cache, heads, dev, metric):
            raise SystemExit(2)


if __name__ == '__main__':
    main()
