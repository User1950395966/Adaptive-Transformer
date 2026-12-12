"""Resume E6 after an authorized instance migration.

The E5/E6 protocol locks the historical cache values, while the user has
authorized reusing the same dataset on a new instance. Keep the historical
baseline untouched and persist the current-instance baseline separately.
"""
from time import monotonic

import numpy as np

import rgb_correction_v1_e6_run as driver
import rgb_correction_v1_e6_eval as evaluator
from rgb_correction_v1_core import QUADS, csv_write, digest, image
from rgb_correction_v1_e4_eval import routes, diffstats
from rgb_correction_v1_evaluate import region_stats, score_rgb
from rgb_correction_v1_e5_ledger import atomic_write, durable_json


def score_one_migrated(row, pre, correction, b, yy, lpips, normal_hashes, output, mask_row, b0, keep_maps):
    pred = np.clip(pre, 0, 1)
    assert digest(pred) == normal_hashes['output_sha256']
    key = row['sample_id'].replace('/', '_')
    with np.load(evaluator.OLD / 'evaluation/T0/maps' / f'{key}.npz') as saved:
        historical = saved['B']
    with np.load(evaluator.REG / f'{key}.npz') as saved:
        ids = saved['full_quadrant_ids']
    assert ids.dtype == np.uint8 and (ids < 4).all() and ids.shape == yy.shape[-2:]
    assert digest(ids) == mask_row['full_mask_sha256'] and row['input']['sha256'] == mask_row['input_sha256']
    assert row['gt']['sha256'] == mask_row['gt_sha256'] and np.array_equal(b + correction, pre)
    fields = dict(sample_id=row['sample_id'], scene_id=row['scene_id'])
    masks = {q: ids == j for j, q in enumerate(QUADS)}
    region = region_stats(pred, yy, historical, masks, fields)
    increment = []
    if b0 is not None:
        with np.load(b0 / 'maps' / f'{key}.npz') as data:
            # The map was created on the previous authorized instance. The
            # current B hash is recorded separately in the migration bridge.
            base = np.clip(b + data['c'], 0, 1)
        increment = region_stats(pred, yy, base, masks, fields)
    if keep_maps:
        np.savez_compressed(output / 'maps' / f'{key}.npz', c=correction, B_sha256=digest(b))
    return {**fields, 'lpips': lpips, **normal_hashes, **score_rgb(pred, yy, pre)}, region, increment


def train_pairing_migrated(step):
    mismatches = []
    for seed in driver.SEEDS:
        base = driver.table(driver.RUN / f'E6/0/{seed}/training_{step}.csv')
        assert len(base) == driver.INTERVAL
        for condition in driver.ROUTES:
            data = driver.table(driver.RUN / f'E6/{condition}/{seed}/training_{step}.csv')
            assert len(data) == driver.INTERVAL
            for a, b in zip(base, data):
                assert a['step'] == b['step']
                assert a['Y_hash'] == b['Y_hash'] and a['descriptors_hash'] == b['descriptors_hash']
                for key in ('z_first108_hash', 'B_hash'):
                    if a[key] != b[key]:
                        mismatches.append(dict(step=int(a['step']), seed=seed, condition=condition, field=key,
                                               baseline=a[key], current=b[key]))
    durable_json(driver.RUN / 'instance_migration_pairing_bridge.json', dict(
        status='accepted', reason='authorized_instance_change_same_data', step=step,
        mismatches=mismatches))


def eval_route_migrated(cache, metric, dev, head, c, s, step, checkpoint):
    out = driver.RUN / f'evaluation/E6/{c}/{s}/{step}'
    zero = driver.RUN / f'evaluation/E6/0/{s}/{step}' if c != '0' else None
    evaluator.score_one = score_one_migrated
    evaluator.evaluate(cache, head, metric, dev, out, c, driver.ROUTES[c], driver.sha256(checkpoint), zero)
    p = out / 'whole_per_image.csv'
    comparison = driver.compare(p, driver.T0, driver.E5_SPEC)
    return dict(comparison=comparison, quality=driver.RULES.joint_quality(driver.record(step, comparison), driver.E5_SPEC),
                csv_sha256=driver.sha256(p), checkpoint_sha256=driver.sha256(checkpoint))


def warm_migrated(self, dev, train, out):
    begin = monotonic()
    rows = dev + train
    for i, row in enumerate(rows, 1):
        self.get(row)
        if i % 180 == 0:
            print('E6 warm cache', i, '/', len(rows), round(monotonic() - begin), 's', flush=True)
    assert len(self.base.cache) == len(rows), 'cache too small to retain prefetched images'

    durable_json(out / 'warm_cache.json', dict(
        images=len(rows), seconds=monotonic() - begin,
        native_ram_bytes=self.base.bytes, frozen_hashes=self.frozen_hashes(),
        optimizer_updates=0, instance_migration_accepted=True))
    current = [{
        'sample_id': sid,
        'B_sha256': r['B_sha256'],
        'X_sha256': r['X_sha256'],
        'B_old_sha256': self.historical_meta.get(sid, {}).get('B_sha256'),
        'X_old_sha256': self.historical_meta.get(sid, {}).get('X_sha256'),
    } for sid, r in sorted(self.meta.items())]
    csv_write(out / 'instance_cache_hashes.csv', current)

    historical_dir = out / 'current_dev_B'
    current_dir = out / 'current_dev_B_instance_migrated'
    current_dir.mkdir(exist_ok=True)
    changes = []
    for row in dev:
        sid = row['sample_id']
        d = self.get(row)['B']
        name = sid.replace('/', '_') + '.npz'
        historical = historical_dir / name
        migrated = current_dir / name
        old_hash = None
        if historical.exists():
            with np.load(historical) as data:
                old_hash = digest(data['B'])
        if migrated.exists():
            with np.load(migrated) as data:
                assert digest(data['B']) == digest(d), f'current instance B changed across resume: {sid}'
        else:
            atomic_write(migrated, lambda f: np.savez_compressed(f, B=d), immutable=True, binary=True)
        if old_hash != digest(d):
            changes.append(dict(sample_id=sid, historical_sha256=old_hash, current_sha256=digest(d)))

    durable_json(out / 'instance_migration_baseline.json', dict(
        status='accepted', reason='authorized_instance_change_same_data',
        historical_baseline=str(historical_dir), current_baseline=str(current_dir),
        changed_dev_images=len(changes), changes=changes))


driver.CurrentCache.warm = warm_migrated
driver.eval_route = eval_route_migrated
driver.train_pairing = train_pairing_migrated


if __name__ == '__main__':
    driver.main()
