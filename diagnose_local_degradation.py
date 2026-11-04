"""Bounded local-degradation counterfactual diagnostic; never opens sealed test."""
import argparse
import csv
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
import torch
import torch.nn.functional as F

from capture_attention import capture_attention
from common import (ROOT, build_model, load_checkpoint, pad_input, predict_float,
                    provenance, read_rgb, sha256, write_json)

CONFIG = ROOT / 'project/configs/local_degradation_followup_v2.json'
MANIFEST = ROOT / 'manifests/rain200l_v1/pairs.jsonl'
CHECKPOINT = ROOT / 'runs/m3_baseline_rain200l_v2_seed100/best.pth'
LAYER = 'decoder_level2.0.attn'


def local_residual_float(image, gt):
    image = np.asarray(image, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    return uniform_filter(np.abs(image - gt).mean(-1), size=7, mode='reflect')


def gaussian_mask(height, width, seed, sigma_fraction=0.15):
    rng = np.random.default_rng(seed)
    cy = rng.uniform(0.25, 0.75) * height
    cx = rng.uniform(0.25, 0.75) * width
    sigma = sigma_fraction * min(height, width)
    yy, xx = np.mgrid[:height, :width]
    mask = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * sigma ** 2)).astype(np.float32)
    return mask, {'center_y': float(cy), 'center_x': float(cx), 'sigma': float(sigma)}


def construct_inputs(rain, gt, mask):
    diff = rain - gt
    local = np.clip(gt + mask[..., None] * diff, 0, 1).astype(np.float32)
    abs_diff = np.abs(diff).mean(-1)
    local_diff = local - gt
    l1_den = float(abs_diff.sum())
    l2_den = float(np.square(diff).sum())
    c_l1 = float(np.abs(local_diff).mean(-1).sum() / max(l1_den, 1e-12))
    c_l2 = float(np.sqrt(np.square(local_diff).sum() / max(l2_den, 1e-12)))
    global_l1 = np.clip(gt + c_l1 * diff, 0, 1).astype(np.float32)
    global_l2 = np.clip(gt + c_l2 * diff, 0, 1).astype(np.float32)
    return {'clean': gt.astype(np.float32), 'original_rain': rain.astype(np.float32),
            'localized': local, 'global_l1': global_l1, 'global_l2': global_l2}, {
                'c_l1': c_l1, 'c_l2': c_l2}


def matching_stats(image, gt):
    diff = image - gt
    residual = np.abs(diff).mean(-1)
    return {'mean_abs_residual': float(residual.mean()),
            'rms_residual': float(np.sqrt(np.square(diff).mean())),
            'residual_area': float((residual > 1e-6).mean()),
            'peak_residual': float(residual.max())}


def region_masks(image, gt, mask, p75):
    residual = local_residual_float(image, gt)
    gray = gt.mean(-1)
    dy, dx = np.gradient(gray)
    gradient = np.hypot(dx, dy)
    high = residual >= p75
    high_gradient = gradient >= np.quantile(gradient, .75)
    return {
        'all': np.ones(residual.shape, dtype=bool),
        'local_core_mask_ge_0.5': mask >= .5,
        'local_transition_0.05_to_0.5': (mask > .05) & (mask < .5),
        'local_outside_mask_le_0.05': mask <= .05,
        'high_residual_fixed_train_p75': high,
        'high_residual_and_high_gradient': high & high_gradient,
        'low_residual_high_gradient': (~high) & high_gradient,
    }, residual


def error_metrics(prediction, gt, regions):
    error = np.square(prediction.astype(np.float64) - gt.astype(np.float64)).mean(-1)
    result = {'mse': float(error.mean()), 'psnr': float(-10 * np.log10(error.mean()))}
    for name, region in regions.items():
        result[name + '_mse'] = float(error[region].mean()) if region.any() else None
        result[name + '_pixels'] = int(region.sum())
        result[name + '_sse_fraction'] = float(error[region].sum() / max(error.sum(), 1e-30)) if region.any() else None
    return result


def add_effect(score, baseline):
    return {**score, **{'delta_' + key: value - baseline[key] if value is not None else None
                        for key, value in score.items() if key.endswith('_mse') or key in ('mse', 'psnr')}}


def reliability_maps(residual, p95, seed):
    d = np.clip(residual / max(p95, 1e-12), 0, 1).astype(np.float32)
    maps = {}
    for direction, base in (('low_residual', d), ('high_residual', 1 - d)):
        for alpha in (.25, 1.0):
            r = 1 - alpha * base
            maps[f'{direction}_a{alpha:g}_aligned'] = r.astype(np.float32)
            shifts = {'shift_y': (round(.17 * residual.shape[0]), 0),
                      'shift_x': (0, round(.17 * residual.shape[1])),
                      'shift_xy': (round(.17 * residual.shape[0]), round(.17 * residual.shape[1]))}
            for label, (dy, dx) in shifts.items():
                maps[f'{direction}_a{alpha:g}_{label}'] = np.roll(r, (dy, dx), axis=(0, 1)).astype(np.float32)
    return maps


def validate_config():
    config = json.loads(CONFIG.read_text())
    if config['parent_sha256'] != sha256(ROOT / 'project/configs/local_degradation_followup_v1.json'):
        raise ValueError('v1 parent config changed')
    if sha256(MANIFEST) != 'c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214':
        raise ValueError('unexpected manifest hash')
    return config


def rows_from_manifest():
    representatives = {}
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    for row in sorted(rows, key=lambda item: int(item['sample_id'].split('/')[-1])):
        if row['project_split'] == 'dev':
            representatives.setdefault(row['scene_id'], row)
    result = list(representatives.values())
    if len(result) != 30:
        raise ValueError(f'expected 30 dev representatives, got {len(result)}')
    return result


def read_pair(row):
    root = ROOT / 'datasets/Rain200L'
    for kind, key in (('input', 'input_path'), ('gt', 'gt_path')):
        if sha256(root / row[key]) != row[kind]['sha256']:
            raise ValueError('dataset hash changed')
    rain = read_rgb(root / row['input_path']).astype(np.float32) / 255
    gt = read_rgb(root / row['gt_path']).astype(np.float32) / 255
    return rain, gt


def forward(model, image, device, records=None, reliability=None):
    if reliability is None:
        return predict_float(model, image)
    x = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
    x, _ = pad_input(x)
    # decoder_level2 operates at half the padded input resolution.
    target_size = (x.shape[-2] // 2, x.shape[-1] // 2)
    r = F.interpolate(torch.from_numpy(reliability)[None, None], size=target_size, mode='area')
    with capture_attention(model, [LAYER], records, reliability={LAYER: r}):
        y, padding = predict_float(model, image)
    return y, padding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/m4_local_v2')
    parser.add_argument('--max-scenes', type=int, default=30)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args()
    config = validate_config()
    rows = rows_from_manifest()
    if args.validate_only:
        print(json.dumps({'status': 'validated', 'scenes': len(rows), 'config_sha256': sha256(CONFIG)}, indent=2))
        return
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but no GPU is available; use --device cpu only for a tiny smoke run')
    if args.output.exists():
        raise FileExistsError('use a fresh output directory')
    if not 1 <= args.max_scenes <= len(rows):
        raise ValueError('--max-scenes must be between 1 and 30')
    torch.set_num_threads(2)
    device = torch.device(args.device)
    model = build_model().to(device).eval()
    checkpoint = load_checkpoint(model, CHECKPOINT)
    normalization = json.loads((ROOT / 'runs/m4_controlled_v1/training_proxy_normalization.json').read_text())
    p75, p95 = float(normalization['p75']), float(normalization['p95'])
    args.output.mkdir(parents=True)
    write_json(args.output / 'config.json', {**provenance(), 'device': args.device,
               'config': config, 'config_sha256': sha256(CONFIG), 'manifest_sha256': sha256(MANIFEST),
               'checkpoint': checkpoint, 'p75': p75, 'p95': p95, 'rows': rows[:args.max_scenes]})
    start = time.perf_counter(); forwards = 0
    all_rows = []
    for index, row in enumerate(rows[:args.max_scenes]):
        rain, gt = read_pair(row)
        mask, mask_meta = gaussian_mask(*rain.shape[:2], config['seed'] + index)
        patterns, matching = construct_inputs(rain, gt, mask)
        scene = {'sample_id': row['sample_id'], 'scene_id': row['scene_id'], 'mask': mask_meta,
                 'matching': matching, 'patterns': {}, 'forwards': 0}
        for pattern, image in patterns.items():
            regions, residual = region_masks(image, gt, mask, p75)
            baseline, padding = predict_float(model, image)
            forwards += 1
            baseline_score = error_metrics(baseline, gt, regions)
            scene['patterns'][pattern] = {'input_stats': matching_stats(image, gt),
                'regions': {name: int(region.sum()) for name, region in regions.items()},
                'padding': padding, 'baseline': baseline_score, 'calibration': []}
            if pattern == 'clean':
                scene['patterns'][pattern]['contract_only'] = True
                continue
            capture = {}
            observed, _ = forward(model, image, device, records=capture)
            forwards += 1
            if not np.array_equal(observed, baseline):
                raise AssertionError('capture changed baseline')
            maps = reliability_maps(residual, p95, config['seed'] + 10000 + index)
            for name, r in maps.items():
                modified, _ = forward(model, image, device, reliability=r)
                forwards += 1
                effect = add_effect(error_metrics(modified, gt, regions), baseline_score)
                scene['patterns'][pattern]['calibration'].append({
                    'strategy': name, 'r_mean': float(r.mean()), 'r_std': float(r.std()), **effect})
                all_rows.append({'sample_id': row['sample_id'], 'scene_id': row['scene_id'],
                                 'pattern': pattern, 'strategy': name, **effect})
        scene['forwards'] = forwards
        write_json(args.output / f'scene_{index:02d}.json', scene)
        write_json(args.output / 'progress.json', {'status': 'running', 'completed_scenes': index + 1,
                   'total_scenes': args.max_scenes, 'forwards': forwards,
                   'wall_seconds': time.perf_counter() - start})
        print('SCENE', index + 1, row['sample_id'], 'forwards', forwards, flush=True)
    with (args.output / 'calibration.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
    complete = {'status': 'complete', 'completed_scenes': args.max_scenes, 'total_scenes': args.max_scenes,
                'forwards': forwards, 'wall_seconds': time.perf_counter() - start,
                'sealed_test_used': False, 'module_training_started': False}
    write_json(args.output / 'completion.json', complete); write_json(args.output / 'progress.json', complete)
    print(json.dumps(complete, indent=2))


if __name__ == '__main__':
    main()
