"""Read-only data recomputation and E4 stop receipt; never trains a model."""
import csv
import hashlib
import json
import random
import statistics
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from rgb_correction_v1_e4_core import E3, E4, OLD, ROOT, PARENT, SEEDS, object_hash
from rgb_correction_v1_e4_run import OBS, eval_summary
from common import sha256, write_json

METRICS = ('lpips', 'psnr', 'ssim', 'mse')
QUADS = ('RH_SH', 'RH_SL', 'RL_SH', 'RL_SL')
VERSION = ROOT / 'runs/rpsa_v4_query_20261124/A0/region_cache'


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def csv_save(path, records):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def evaluation(seed, step):
    if step == 2000:
        return E4 / 'E4_0/reproduction' / str(seed)
    return E4 / 'evaluation/E4_A/0' / str(seed) / str(step)


def scenes(by_image):
    groups = defaultdict(list)
    for row in by_image.values():
        groups[row['scene_id']].append(row)
    assert len(groups) == 30 and all(len(v) == 6 for v in groups.values())
    return {s: {m: statistics.fmean(float(r[m]) for r in rs) for m in METRICS}
            for s, rs in sorted(groups.items())}


def window(observations, threshold=.0005):
    intervals = []
    stable_step = None
    streak = 0
    for prev, cur in zip(observations, observations[1:]):
        assert cur['step'] - prev['step'] == 500
        changes = {m: abs(cur['metrics'][m]['mu'] / prev['metrics'][m]['mu'] - 1)
                   for m in ('psnr', 'ssim', 'mse')}
        passed = all(c < threshold for c in changes.values())
        streak = streak + 1 if passed and cur['guard_pass'] else 0
        intervals.append({'from_step': prev['step'], 'to_step': cur['step'],
                          **changes, 'stable': passed, 'end_guard_pass': cur['guard_pass'],
                          'consecutive': streak})
        if streak == 3 and stable_step is None:
            stable_step = cur['step']
    return stable_step, intervals


def schedule_audit(train):
    parent_checks, failed_attempts, checkpoints = {}, [], []
    spec = json.loads((E4 / 'protocol_spec.json').read_text())
    current_updates = 0
    for seed in SEEDS:
        rng = random.Random(seed)
        p = E4 / 'sampling' / f'{seed}_2000.csv'
        desc = rows(p)
        assert len(desc) == 48000 and desc[:16000] == rows(E3 / 'sampling' / f'{seed}_2000.csv')
        batches = {}
        for i, d in enumerate(desc):
            step, item = divmod(i, 8)
            tr = train[rng.randrange(len(train))]
            y = rng.randint(3, tr['input']['height'] - 131)
            x = rng.randint(3, tr['input']['width'] - 131)
            assert d == dict(step=str(step + 1), item=str(item), sample_id=tr['sample_id'], y=str(y), x=str(x))
            batches.setdefault(step + 1, []).append({'sample_id': tr['sample_id'], 'y': y, 'x': x})
        parent = torch.load(PARENT[seed], map_location='cpu', weights_only=False)
        assert sha256(PARENT[seed]) == spec['parents'][str(seed)]['sha256']
        out = E4 / 'E4_A/0' / str(seed)
        logs = rows(out / 'training.csv')
        assert [int(r['step']) for r in logs] == list(range(2001, 5001))
        assert len(parent['logs']) == 500 and all(
            row['descriptors_hash'] == object_hash(batches[row['step']]) for row in parent['logs'])
        for row in logs:
            step = int(row['step'])
            assert row['descriptors_hash'] == object_hash(batches[step])
            for slot in ('rain', 'structure'):
                assert int(row[f'{slot}_optimizer_step']) == step
                assert all(float(row[f'{slot}_{k}']) == 0 for k in ('weight_l2', 'grad_l2', 'delta_l2', 'exp_avg_l2', 'exp_avg_sq_l2'))
            assert all(np.isfinite(float(row[k])) for k in ('loss', 'raw_mse', 'lpips', 'gradient_before_clip'))
        for step in (2000, *OBS):
            cp = out / ('initial.pth' if step == 2000 else f'checkpoint_{step}.pth')
            ck = torch.load(cp, map_location='cpu', weights_only=False)
            assert ck['step'] == step and ck['next_batch'] == batches[step+1]
            assert ck['seed'] == seed and ck['condition'] == '0'
            assert ck['optimizer']['param_groups'] == parent['optimizer']['param_groups']
            assert set(ck['optimizer']['state']) == set(parent['optimizer']['state'])
            for (name, weight), param_id in zip(ck['head'].items(), ck['optimizer']['param_groups'][0]['params'], strict=True):
                state = ck['optimizer']['state'][param_id]
                assert int(state['step']) == step and torch.isfinite(weight).all()
                for moment in ('exp_avg', 'exp_avg_sq'):
                    assert state[moment].shape == weight.shape and torch.isfinite(state[moment]).all()
                    if name == 'first.weight':
                        assert not state[moment][:, 108:].any() and not weight[:, 108:].any()
            if step == 2000:
                for key in ('head', 'optimizer', 'rng'):
                    assert object_hash(ck[key]) == object_hash(parent[key])
                parent_checks[str(seed)] = {'parent_sha256': sha256(PARENT[seed]),
                    'parent_saved_next_batch': parent['next_batch'], 'reconstructed_next_batch_sha256': object_hash(batches[2001]),
                    'prefix_csv_sha256': sha256(E3 / 'sampling' / f'{seed}_2000.csv'), 'schedule_sha256': sha256(p),
                    'head_hash': object_hash(ck['head']), 'optimizer_hash': object_hash(ck['optimizer']), 'rng_hash': object_hash(ck['rng'])}
            ev = json.loads((evaluation(seed, step) / 'summary.json').read_text())
            assert ev['head_hash_before'] == ev['head_hash_after'] == object_hash(ck['head'])
            checkpoints.append({'seed': seed, 'step': step, 'sha256': sha256(cp),
                                'head_hash': ev['head_hash_before'], 'optimizer_hash': object_hash(ck['optimizer']),
                                'rng_hash': object_hash(ck['rng']), 'next_batch_hash': object_hash(ck['next_batch'])})
        assert json.loads((out / 'restoration.json').read_text())['status'] == 'pass'
        current_updates += len(logs)
    for p in sorted(E4.glob('invalidated/*/*/latest.pth')):
        ck = torch.load(p, map_location='cpu', weights_only=False)
        n = ck['step'] - 2000
        assert n == len(ck['logs']) == len(rows(p.parent / 'training.csv'))
        failed_attempts.append({'checkpoint': str(p), 'sha256': sha256(p), 'last_saved_step': ck['step'], 'updates_at_least': n})
    return dict(checkpoints=checkpoints, parents=parent_checks, recorded_E4_A_updates=current_updates,
                invalidated_attempts=failed_attempts, invalidated_updates_at_least=sum(r['updates_at_least'] for r in failed_attempts),
                invalidated_unsaved_update_count=None, sampling_descriptors=144000, matched_prefix_descriptors=48000)


def image_audit(row, tables):
    sid = row['sample_id']
    key = sid.replace('/', '_')
    with Image.open(ROOT / 'datasets/Rain200L' / row['gt_path']) as im:
        gt = (np.array(im).astype(np.float32) / 255).transpose(2, 0, 1).astype(np.float64)
    with np.load(OLD / 'evaluation/T0/maps' / f'{key}.npz') as z:
        baseline = z['B']
    with np.load(VERSION / f'{key}.npz') as z:
        ids = z['full_quadrant_ids']
    e0 = baseline.astype(np.float64) - gt
    masks = [ids == k for k in range(4)]
    norm = e0.size
    err = 0.
    for folder, whole, region in tables:
        r = whole[sid]
        with np.load(folder / 'maps' / f'{key}.npz') as z:
            c = z['c']
        p = np.clip(baseline + c, 0, 1)
        assert baseline.dtype == c.dtype == np.float32 and np.isfinite(p).all()
        assert digest(c) == r['c_sha256'] and digest(p) == r['output_sha256']
        e = p.astype(np.float64) - gt
        d = p.astype(np.float64) - baseline
        mse = np.mean(e**2)
        assert abs(mse - float(r['mse'])) < 1e-12
        contributions = []
        for q, mask in zip(QUADS, masks, strict=True):
            z = region[sid, q]
            assert int(z['valid_count']) == mask.sum()
            sse = (e[:, mask]**2).sum()
            err = max(err, abs(sse - float(z['sse'])))
            assert abs(sse - float(z['sse'])) < 1e-10
            assert abs(float(z['cross_contribution']) - (2 * e0[:, mask] * d[:, mask]).sum()/norm) < 1e-12
            assert abs(float(z['energy_contribution']) - (d[:, mask]**2).sum()/norm) < 1e-12
            contributions.append(float(z['contribution']))
        assert abs(sum(contributions) - mse) < 1e-12
    return err


def main():
    manifest = [json.loads(line) for line in (ROOT / 'manifests/rain200l_v1/pairs.jsonl').read_text().splitlines()]
    train = sorted((r for r in manifest if r['project_split'] == 'train'), key=lambda r: r['sample_id'])
    dev = [r for r in manifest if r['project_split'] == 'dev']
    assert len(train) == 1620 and len(dev) == 180
    checkpoint = schedule_audit(train)
    write_json(E4 / 'checkpoint_audit.json', checkpoint)
    t0rows = {r['sample_id']: r for r in rows(OLD / 'evaluation/T0/whole_per_image.csv')}
    t0 = scenes(t0rows)
    obs = {str(s): [] for s in SEEDS}
    tables, tails, damage, checks, interval_rows = [], [], [], [], []
    max_err = 0.
    for seed in SEEDS:
        for step in (2000, *OBS):
            folder = evaluation(seed, step)
            whole = {r['sample_id']: r for r in rows(folder / 'whole_per_image.csv')}
            region = {(r['sample_id'], r['quadrant']): r for r in rows(folder / 'quadrants_per_image.csv')}
            assert whole.keys() == t0rows.keys() and len(region) == 720
            tables.append((folder, whole, region))
            current = scenes(whole)
            saved = {r['scene_id']: r for r in rows(folder / 'whole_per_scene.csv')}
            summary = eval_summary(seed, step)
            ids = np.random.default_rng(20261202).integers(0, 30, (10000, 30))
            calc = {}
            assert current.keys() == t0.keys() == saved.keys()
            for m in METRICS:
                assert all(abs(current[s][m] - float(saved[s][m])) < 1e-13 for s in current)
                x, y = [np.array([table[s][m] for s in current]) for table in (current, t0)]
                rel = m in ('lpips', 'mse')
                a, b = statistics.fmean(x), statistics.fmean(y)
                draw = x[ids].mean(1) / y[ids].mean(1) - 1 if rel else (x-y)[ids].mean(1)
                calc[m] = a/b - 1 if rel else statistics.fmean(x-y)
                values = {'mu': a, 'ref_mu': b, 'point': calc[m],
                          **{f'q{q:02}': float(np.quantile(draw, q/100)) for q in (5, 95, 99)}}
                er = max(abs(float(summary['metrics'][m][k])-v) for k, v in values.items())
                assert er < 1e-12
                max_err = max(max_err, er)
                checks.append({'seed': seed, 'step': step, 'metric': m, **values})
            assert summary['guard_pass'] == (calc['lpips'] <= -.005 and calc['psnr'] >= -.05 and calc['ssim'] >= -.0005 and calc['mse'] <= .01)
            obs[str(seed)].append(summary)
            for unit, data, ref in (('image', whole, t0rows), ('scene', current, t0)):
                for m in METRICS:
                    worse = sum((float(r[m]) > float(ref[s][m])) if m in ('mse', 'lpips') else (float(r[m]) < float(ref[s][m])) for s, r in data.items())
                    damage.append({'seed': seed, 'step': step, 'unit': unit, 'metric': m, 'count': worse, 'total': len(data), 'fraction': worse/len(data)})
            diffs = [{'seed': seed, 'step': step, 'sample_id': s, 'scene_id': r['scene_id'],
                      **{m: float(r[m]) - float(t0rows[s][m]) for m in METRICS}} for s, r in whole.items()]
            tails.extend(sorted(diffs, key=lambda r: (r['psnr'], r['sample_id'])))
    stable = {}
    for seed, observations in obs.items():
        step, intervals = window(observations)
        stable[seed] = step
        interval_rows.extend({'seed': seed, **row} for row in intervals)
    assert all(row['guard_pass'] for records in obs.values() for row in records[1:])
    assert any(step is None for step in stable.values())
    assert not list((E4 / 'E4_B').glob('*/*/training.csv'))
    out = E4 / 'E4_A'
    csv_save(out / 'guard_intervals.csv', checks)
    csv_save(out / 'stability_intervals.csv', interval_rows)
    csv_save(out / 'damage_counts.csv', damage)
    csv_save(out / 'PSNR_tail_vs_T0.csv', tails)
    write_json(out / 'decision.json', {'status': 'base_not_stable_by_max', 'stable_steps': stable,
        'observations': obs, 'intervals': interval_rows, 'threshold_strict_lt': .0005, 'E4_B_allowed': False,
        'protocol_clean': False, 'deviation': 'Discarded optimizer updates exceeded the E4-A budget; quality and stability evaluated retrospectively.'})
    for phase in ('E4_B', 'E4_C'):
        (E4 / phase).mkdir(exist_ok=True)
        write_json(E4 / phase / 'status.json', {'status': 'not_executed', 'reason': 'base_not_stable_by_max', 'optimizer_updates': 0})
    print('Audit: checkpoints, descriptors and intervals passed; reconstructing', len(tables) * len(dev), 'outputs', flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        max_sse = max(pool.map(lambda row: image_audit(row, tables), dev))
    review = {'status': 'pass', 'outputs_reconstructed': len(tables)*len(dev), 'quadrant_sse_checks': 4*len(tables)*len(dev),
              'max_SSE_difference': max_sse, 'max_interval_difference': max_err, 'new_optimizer_updates': 0, 'sealed_test_images_read': 0}
    write_json(E4 / 'independent_review.json', review)
    print(json.dumps(review), flush=True)


if __name__ == '__main__':
    main()
