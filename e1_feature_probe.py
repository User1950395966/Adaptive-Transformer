"""E1: train a tiny frozen-feature difficulty probe and evaluate fixed controls."""
import argparse, csv, hashlib, json, math, random, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ROOT, build_model, load_checkpoint, pad_input, provenance, read_rgb, sha256, write_json


CONFIG = ROOT / 'project/configs/e1_feature_probe_v1.json'
MANIFEST = ROOT / 'manifests/rain200l_v1/pairs.jsonl'
DATA = ROOT / 'datasets/Rain200L'
CLIP = 0.25


def rows():
    return [json.loads(x) for x in MANIFEST.read_text().splitlines()]


def verify(rows_all):
    train = [r for r in rows_all if r['project_split'] == 'train']
    dev = [r for r in rows_all if r['project_split'] == 'dev']
    if len(train) != 1620 or len(dev) != 180:
        raise ValueError('Unexpected split sizes')
    if len({r['scene_id'] for r in dev}) != 30 or len({r['scene_id'] for r in train}) != 270:
        raise ValueError('Unexpected clean scene counts')
    if {r['scene_id'] for r in train} & {r['scene_id'] for r in dev}:
        raise ValueError('Train/dev scene overlap')
    for r in train + dev:
        for key, pathkey in [('input', 'input_path'), ('gt', 'gt_path')]:
            if sha256(DATA / r[pathkey]) != r[key]['sha256']:
                raise ValueError('Dataset hash changed: ' + r[pathkey])
    return train, dev


def patch_batch(train, rng, batch=4, patch=128):
    xs, ys = [], []
    for _ in range(batch):
        r = train[rng.randrange(len(train))]
        a, b = read_rgb(DATA / r['input_path']), read_rgb(DATA / r['gt_path'])
        h, w = a.shape[:2]
        y, x = rng.randrange(h - patch + 1), rng.randrange(w - patch + 1)
        a, b = a[y:y + patch, x:x + patch], b[y:y + patch, x:x + patch]
        rot, flip = rng.randrange(4), rng.randrange(2)
        a, b = np.rot90(a, rot), np.rot90(b, rot)
        if flip:
            a, b = np.flip(a, 1), np.flip(b, 1)
        xs.append(torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float() / 255)
        ys.append(torch.from_numpy(np.ascontiguousarray(b)).permute(2, 0, 1).float() / 255)
    return torch.stack(xs), torch.stack(ys)


def target_map(pred, gt):
    # Decoder level2 is input/2; area pooling matches its spatial support.
    err = (pred - gt).abs().mean(1, keepdim=True)
    return F.avg_pool2d(err, kernel_size=2, stride=2).div(CLIP).clamp(0, 1)


def input_proxy(x, pred):
    return (x - pred).abs().mean(1, keepdim=True).div(CLIP).clamp(0, 1)


def spearman(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.size < 2 or np.std(a) == 0 or np.std(b) == 0:
        return 0.0
    ra = np.argsort(np.argsort(a, kind='mergesort'), kind='mergesort').astype(np.float64)
    rb = np.argsort(np.argsort(b, kind='mergesort'), kind='mergesort').astype(np.float64)
    return float(np.corrcoef(ra, rb)[0, 1])


def block_shuffle(z, rng, block=8):
    # Permute coarse blocks, retaining exact mean/variance and block-local smoothness.
    h, w = z.shape
    if h % block or w % block:
        raise ValueError('shuffle block must tile feature map')
    bh, bw = h // block, w // block
    blocks = z.reshape(bh, block, bw, block).transpose(0, 2, 1, 3).reshape(bh * bw, block, block)
    perm = rng.permutation(len(blocks))
    out = blocks[perm].reshape(bh, bw, block, block).transpose(0, 2, 1, 3).reshape(h, w)
    return out


def neighbour_diff(z):
    return float(0.5 * (np.abs(z[..., 1:] - z[..., :-1]).mean() + np.abs(z[:, 1:] - z[:, :-1]).mean()))


def percentile_sample(arr, q=0.2):
    n = arr.size
    k = max(1, int(math.ceil(n * q)))
    ix = np.argpartition(arr, -k)[-k:]
    return set(ix.tolist())


def evaluate_source(source, pred, target, max_pixels=4096):
    p = np.asarray(source, dtype=np.float32).reshape(-1)
    t = np.asarray(target, dtype=np.float32).reshape(-1)
    if p.size > max_pixels:
        ix = np.linspace(0, p.size - 1, max_pixels, dtype=np.int64)
        p, t = p[ix], t[ix]
    corr = spearman(p, t)
    k = max(1, int(math.ceil(p.size * 0.2)))
    pi = set(np.argpartition(p, -k)[-k:].tolist())
    ti = set(np.argpartition(t, -k)[-k:].tolist())
    hit = len(pi & ti) / k
    bins = []
    for lo in np.linspace(0, 1, 11)[:-1]:
        hi = lo + 0.1
        mask = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        bins.append({'bin_lo': float(lo), 'bin_hi': float(hi), 'count': int(mask.sum()),
                     'pred_mean': float(p[mask].mean()) if mask.any() else None,
                     'target_mean': float(t[mask].mean()) if mask.any() else None})
    return {'spearman': corr, 'top20_hit': float(hit), 'calibration': bins,
            'pred_mean': float(p.mean()), 'pred_std': float(p.std()),
            'target_mean': float(t.mean()), 'target_std': float(t.std())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = json.loads(CONFIG.read_text())
    if sha256(MANIFEST) != 'c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214':
        raise ValueError('Manifest hash changed')
    train, dev = verify(rows())
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    seed = cfg['seed']
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device(args.device if args.device == 'cuda' and torch.cuda.is_available() else 'cpu')
    model = build_model(seed)
    checkpoint = load_checkpoint(model, ROOT / 'runs/m3_baseline_rain200l_v2_seed100/best.pth')
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    captured = {}
    handle = model.decoder_level2.register_forward_hook(lambda _m, _i, o: captured.__setitem__('feature', o))
    probe = nn.Conv2d(cfg['feature_channels'], 1, 1).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    rng = random.Random(seed)
    # Calibration pass is fixed and separate from optimization; it defines constant control.
    calibration_values = []
    with torch.no_grad():
        for _ in range(cfg['calibration_patches']):
            x, gt = patch_batch(train, rng, batch=1, patch=cfg['patch_size'])
            x, gt = x.to(device), gt.to(device)
            captured.clear(); pred = model(x)
            calibration_values.append(float(target_map(pred, gt).mean().cpu()))
    constant = float(np.mean(calibration_values))
    # Reset sampling RNG so the optimization sequence is fully specified after calibration.
    rng = random.Random(seed)
    losses = []
    wall = time.perf_counter()
    for step in range(1, cfg['updates'] + 1):
        x, gt = patch_batch(train, rng, batch=cfg['batch_size'], patch=cfg['patch_size'])
        x, gt = x.to(device), gt.to(device)
        with torch.no_grad():
            captured.clear(); pred = model(x)
            feat = captured['feature'].detach()
            tgt = target_map(pred, gt).detach()
        optimizer.zero_grad(set_to_none=True)
        out = torch.sigmoid(probe(feat))
        loss = F.mse_loss(out, tgt)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step in (1, 100, 250, 500):
            print({'probe_update': step, 'loss': losses[-1], 'grad_norm': float(norm)}, flush=True)
    probe_hash = hashlib.sha256(torch.cat([p.detach().cpu().reshape(-1) for p in probe.parameters()]).numpy().tobytes()).hexdigest()
    args.output.mkdir(parents=True)
    write_json(args.output / 'config.json', {**cfg, **provenance(), 'device': str(device), 'allow_tf32': False,
        'manifest_sha256': sha256(MANIFEST), 'checkpoint': checkpoint,
        'checkpoint_sha256': sha256(ROOT / 'runs/m3_baseline_rain200l_v2_seed100/best.pth'),
        'probe_parameter_sha256': probe_hash, 'constant_train_target_mean': constant,
        'calibration_values_mean': constant, 'calibration_values_std': float(np.std(calibration_values)),
        'training_wall_seconds': time.perf_counter() - wall, 'sealed_test_used': False})
    torch.save({'state_dict': probe.state_dict(), 'config': cfg, 'constant_train_target_mean': constant,
                'probe_parameter_sha256': probe_hash}, args.output / 'probe.pth')
    write_json(args.output / 'training.json', {'updates': cfg['updates'], 'loss_first': losses[:10],
        'loss_last': losses[-10:], 'loss_min': float(np.min(losses)), 'loss_final': losses[-1],
        'parameter_sha256': probe_hash})
    # Evaluate all 180 dev pairs; prediction paths use only input and frozen model/features.
    scenes = {}
    rows_out = []
    shuffle_rng = np.random.default_rng(seed)
    with torch.no_grad():
        for i, r in enumerate(sorted(dev, key=lambda z: z['sample_id'])):
            a = read_rgb(DATA / r['input_path']).astype(np.float32) / 255
            gt = read_rgb(DATA / r['gt_path']).astype(np.float32) / 255
            x = torch.from_numpy(a).permute(2, 0, 1).unsqueeze(0).to(device)
            xpad, padding = pad_input(x)
            captured.clear(); predpad = model(xpad)
            pred = predpad[..., :a.shape[0], :a.shape[1]]
            feat = captured['feature']
            gt_t = torch.from_numpy(gt).permute(2, 0, 1).unsqueeze(0).to(device)
            gtpad, _ = pad_input(gt_t)
            t = target_map(predpad, gtpad)[0, 0].cpu().numpy()
            ip = input_proxy(pred.new_tensor(xpad[..., :a.shape[0], :a.shape[1]]), pred)[0, 0].cpu().numpy()
            fp_native = torch.sigmoid(probe(feat))[0, 0].cpu().numpy()
            # Feature map is on padded input/2; crop then upscale to original output grid.
            fh, fw = (a.shape[0] + padding['pad_bottom']) // 2, (a.shape[1] + padding['pad_right']) // 2
            fp_native = fp_native[:fh, :fw]
            sh_native = block_shuffle(fp_native, shuffle_rng, cfg['shuffle_block']) if fp_native.shape[0] % cfg['shuffle_block'] == 0 and fp_native.shape[1] % cfg['shuffle_block'] == 0 else np.roll(fp_native, (int(shuffle_rng.integers(fp_native.shape[0])), int(shuffle_rng.integers(fp_native.shape[1]))), axis=(0,1))
            fp = torch.from_numpy(fp_native).float()[None, None]
            fp = F.interpolate(fp, size=a.shape[:2], mode='bilinear', align_corners=False)[0, 0].numpy().clip(0, 1)
            sh = F.interpolate(torch.from_numpy(sh_native).float()[None, None], size=a.shape[:2], mode='bilinear', align_corners=False)[0, 0].numpy().clip(0, 1)
            # Use output-sized target for fair scoring; target_map is feature-sized, upsample it.
            tt = torch.from_numpy(t).float()[None, None]
            tt = F.interpolate(tt, size=a.shape[:2], mode='bilinear', align_corners=False)[0, 0].numpy().clip(0, 1)
            sources = {'input_residual_proxy': ip, 'feature_probe': fp,
                       'constant_train_target_mean': np.full_like(fp, constant), 'spatial_block_shuffle': sh}
            row = {'sample_id': r['sample_id'], 'scene_id': r['scene_id'], 'padding': padding}
            for name, arr in sources.items():
                ev = evaluate_source(arr, tt)
                row[name] = ev
            row['shuffle_mean_before'] = float(fp.mean()); row['shuffle_mean_after'] = float(sh.mean())
            row['shuffle_var_before'] = float(fp.var()); row['shuffle_var_after'] = float(sh.var())
            row['shuffle_neighbour_diff_before'] = neighbour_diff(fp); row['shuffle_neighbour_diff_after'] = neighbour_diff(sh)
            rows_out.append(row); scenes.setdefault(r['scene_id'], []).append(row)
            if (i + 1) % 30 == 0: print('dev evaluated', i + 1, flush=True)
    # Scene-level aggregation and cross-rain ranking stability.
    scene_summary = {}
    for scene, rr in sorted(scenes.items()):
        ss = {}
        for name in ['input_residual_proxy', 'feature_probe', 'constant_train_target_mean', 'spatial_block_shuffle']:
            vals = [x[name] for x in rr]
            ss[name] = {'spearman_mean': float(np.mean([v['spearman'] for v in vals])),
                        'top20_hit_mean': float(np.mean([v['top20_hit'] for v in vals]))}
            target_rank = [x[name]['target_mean'] for x in rr]
            # Per-rain predicted difficulty is pred_mean; compare ordering to actual target difficulty.
            ss[name]['cross_rain_rank_spearman'] = spearman([x[name]['pred_mean'] for x in rr], target_rank)
            ss[name]['calibration'] = [
                {'bin_lo': v['bin_lo'], 'bin_hi': v['bin_hi'], 'count': int(sum(x[name]['calibration'][j]['count'] for x in rr)),
                 'pred_mean': float(np.mean([x[name]['calibration'][j]['pred_mean'] for x in rr if x[name]['calibration'][j]['pred_mean'] is not None])) if any(x[name]['calibration'][j]['pred_mean'] is not None for x in rr) else None,
                 'target_mean': float(np.mean([x[name]['calibration'][j]['target_mean'] for x in rr if x[name]['calibration'][j]['target_mean'] is not None])) if any(x[name]['calibration'][j]['target_mean'] is not None for x in rr) else None}
                for j, v in enumerate(vals[0]['calibration'])]
        scene_summary[scene] = ss
    names = ['input_residual_proxy', 'feature_probe', 'constant_train_target_mean', 'spatial_block_shuffle']
    aggregate = {}
    for name in names:
        aggregate[name] = {k: float(np.mean([scene_summary[s][name][k] for s in scene_summary]))
                           for k in ['spearman_mean', 'top20_hit_mean', 'cross_rain_rank_spearman']}
    # Predeclared stop: E2 only if feature probe beats input and both controls on all primary means.
    f, ip, co, sh = (aggregate[n] for n in names)
    e2 = (f['spearman_mean'] > ip['spearman_mean'] and f['spearman_mean'] > co['spearman_mean'] and
          f['spearman_mean'] > sh['spearman_mean'] and f['cross_rain_rank_spearman'] > 0.2)
    summary = {'status': 'complete', 'decision': 'recommend E2 injection-location comparison' if e2 else 'stop E1; do not enter E2',
               'e2_recommendation': bool(e2), 'independent_clean_scenes': len(scene_summary),
               'dev_images': len(rows_out), 'aggregate': aggregate, 'scene_summary': scene_summary,
               'shuffle_diagnostics': {'mean_abs_delta': float(np.mean([abs(x['shuffle_mean_before']-x['shuffle_mean_after']) for x in rows_out])),
                                       'var_abs_delta': float(np.mean([abs(x['shuffle_var_before']-x['shuffle_var_after']) for x in rows_out])),
                                       'neighbour_diff_ratio_mean': float(np.mean([x['shuffle_neighbour_diff_after'] / max(x['shuffle_neighbour_diff_before'], 1e-12) for x in rows_out]))},
               'sealed_test_used': False, 'target_uses_gt_only_for_scoring': True}
    write_json(args.output / 'summary.json', summary)
    with (args.output / 'per_image.jsonl').open('w') as f:
        for row in rows_out: f.write(json.dumps(row, ensure_ascii=False) + '\n')
    handle.remove()
    print({'decision': summary['decision'], 'aggregate': aggregate, 'wall_seconds': time.perf_counter() - wall}, flush=True)


if __name__ == '__main__':
    main()
