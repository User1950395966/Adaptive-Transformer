"""Evaluate the current FP32 instance, retaining the originally locked T0."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil

import numpy as np
import torch

from rgb_correction_v1_core import ROOT, QUADS, csv_write, digest, image, object_hash, rng_state, restore_rng
from rgb_correction_v1_e4_eval import routes, diffstats
from rgb_correction_v1_e4_fastcache import aligned_tensors
from rgb_correction_v1_evaluate import region_stats, summarize_scenes, score_rgb
from rgb_correction_v1_e5_decide import read_json
from rgb_correction_v1_e5_ledger import durable_json, sync_dir
from rgb_correction_v1_e5_zero import OLD, RUN

REG = ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache'


def score_one(row, pre, correction, b, yy, lpips, normal_hashes, output, mask_row, b0, keep_maps):
    pred = np.clip(pre, 0, 1)
    assert digest(pred) == normal_hashes['output_sha256']
    key = row['sample_id'].replace('/', '_')
    with np.load(OLD/'evaluation/T0/maps'/f'{key}.npz') as saved:
        historical = saved['B']
    with np.load(REG/f'{key}.npz') as saved:
        ids = saved['full_quadrant_ids']
    assert ids.dtype == np.uint8 and (ids < 4).all() and ids.shape == yy.shape[-2:]
    assert digest(ids) == mask_row['full_mask_sha256'] and row['input']['sha256'] == mask_row['input_sha256']
    assert row['gt']['sha256'] == mask_row['gt_sha256'] and np.array_equal(b + correction, pre)
    fields = dict(sample_id=row['sample_id'], scene_id=row['scene_id'])
    masks = {q: ids == j for j, q in enumerate(QUADS)}
    region = region_stats(pred, yy, historical, masks, fields)
    increment = []
    if b0 is not None:
        with np.load(b0/'maps'/f'{key}.npz') as data:
            assert digest(b) == str(data['B_sha256'])
            base = np.clip(b + data['c'], 0, 1)
        increment = region_stats(pred, yy, base, masks, fields)
    if keep_maps: np.savez_compressed(output/'maps'/f'{key}.npz', c=correction, B_sha256=digest(b))
    return {**fields, 'lpips':lpips, **normal_hashes, **score_rgb(pred, yy, pre)}, region, increment


@torch.no_grad()
def evaluate(cache, head, metric, dev, out, label, route, checkpoint_hash, b0=None):
    if out.exists():
        summary = read_json(out/'summary.json')
        assert summary['checkpoint_sha256'] == checkpoint_hash
        return summary
    stage = out.with_name(out.name+'.partial')
    if stage.exists():
        shutil.rmtree(stage)
    (stage/'maps').mkdir(parents=True)
    rng = rng_state()
    before = object_hash(head.state_dict())
    head.eval()
    defs = {'normal': route}
    if label != '0':
        defs.update({k:v for k,v in routes(label,route).items() if k.startswith('drop_')})
        defs['normal_repeat'] = route
    regions = {r['sample_id']:r for r in read_json(REG/'index.json')['images']}
    checks = []
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            tasks = []
            for i, row in enumerate(dev):
                z, b = aligned_tensors(cache, row, route)
                c = head(z)
                pre = b+c
                pred = pre.clamp(0, 1)
                pp = pred[0].cpu().numpy()
                for name, slots in list(defs.items())[1:]:
                    alt = z.clone()
                    for j in range(2):
                        if slots[j] == 'zero':
                            alt[:, 108+j] = 0
                    other = (b+head(alt)).clamp(0, 1)[0].cpu().numpy()
                    checks.append(dict(sample_id=row['sample_id'], scene_id=row['scene_id'], mode=name,
                                       **diffstats(other, pp)))
                hashes = dict(output_sha256=digest(pp), c_sha256=digest(c[0]), shared_hash=digest(z[:, :108]),
                              B_hash=digest(b), slot_r_hash=digest(z[:, 108:109]), slot_s_hash=digest(z[:, 109:110]))
                # Every intervention prediction for this sample is complete before GT access.
                y = image(row, 'gt').cuda()
                lp = float(metric(pred, y, normalize=True).mean())
                tasks.append(pool.submit(score_one, row, pre[0].cpu().numpy(), c[0].cpu().numpy(), b[0].cpu().numpy(),
                                         y[0].cpu().numpy(), lp, hashes, stage, regions[row['sample_id']], b0, label == '0'))
                if (i+1)%30 == 0:
                    print('E6 dev', out, i+1, '/180', flush=True)
            outputs = [t.result() for t in tasks]
        whole = [x for x, _, _ in outputs]
        reg = [r for _, x, _ in outputs for r in x]
        inc = [r for _, _, x in outputs for r in x]
        assert len(whole) == 180 and len(reg) == 720
        for name, rows in [('whole_per_image', whole), ('whole_per_scene', summarize_scenes(whole)),
                           ('quadrants_per_image', reg), ('quadrants_per_scene', summarize_scenes(reg, True)),
                           ('increment_vs_B0_per_image', inc), ('increment_vs_B0_per_scene', summarize_scenes(inc, True)),
                           ('dependency_per_image', checks)]:
            if rows:
                csv_write(stage/f'{name}.csv', rows)
        use = {}
        if checks:
            noise = float(np.mean([r['rms'] for r in summarize_scenes([x for x in checks if x['mode']=='normal_repeat'])]))
            threshold = max(10*noise, 1e-8)
            for tag in ('r','s'):
                ds = [x for x in checks if x['mode']=='drop_'+tag]
                if ds:
                    rms = float(np.mean([r['rms'] for r in summarize_scenes(ds)]))
                    use[tag] = dict(mean_scene_drop_RMS=rms, mean_scene_repeat_RMS=noise, threshold=threshold, pass_=rms>threshold)
                    use[tag]['pass'] = use[tag].pop('pass_')
        assert object_hash(head.state_dict()) == before and cache.frozen_initial == cache.frozen_hashes()
        summary = dict(status='complete', images=180, scenes=30, usage=use, checkpoint_sha256=checkpoint_hash,
                       max_identity_error=max(r['identity_error'] for r in reg+inc), optimizer_updates=0,
                       region_reference='original T0', output_reconstruction='current instance B plus checkpoint FP32 c', retained_maps=(label=='0'))
        durable_json(stage/'summary.json', summary, immutable=True)
        stage.rename(out)
        sync_dir(out.parent)
        return summary
    finally:
        restore_rng(rng)
