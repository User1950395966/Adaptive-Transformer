"""Frozen checkpoint audit with paired scene statistics; no training or test images."""
import argparse
import csv
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from common import ROOT, build_model, load_checkpoint, predict, provenance, read_rgb, sha256, write_json
from feasibility_train import install_gate
from metrics import mse_psnr


RUNS = {
    'baseline49k': 'm3_baseline_rain200l_v2_seed100',
    't0_s100': 'feasibility_t0_3000_20261105',
    't1_s100': 'feasibility_t1_3000_20261107',
    't2_s100': 'feasibility_t2_3000_20261108',
    't1_s101': 'feasibility_t1_3000_seed101_20261108',
    't2_s101': 'feasibility_t2_3000_seed101_20261109',
}
MANIFEST_HASH = 'c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214'


def paired_summary(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError('Paired finite per-scene differences are required')
    draws = np.random.default_rng(20261110).integers(0, len(values), (10000, len(values)))
    return {'n': len(values), 'mean': float(values.mean()), 'median': float(np.median(values)),
            'ci95': np.quantile(values[draws].mean(1), [.025, .975]).tolist(),
            'positive': int((values > 0).sum()), 'negative': int((values < 0).sum()),
            'min': float(values.min()), 'max': float(values.max())}


@contextmanager
def gate_intervention(gate, mode):
    if mode == 'native':
        yield
        return
    if mode == 'off':
        original = gate.forward
        gate.forward = gate.base.forward
        try:
            yield
        finally:
            gate.forward = original
        return
    if mode not in ('constant', 'shift'):
        raise ValueError(mode)

    def replace_raw(module, inputs, raw):
        if mode == 'shift':
            return torch.roll(raw, (raw.shape[-2] // 3, raw.shape[-1] // 3), (-2, -1))
        scale = gate.gate_scale.detach()
        if scale.abs().item() < 1e-12:
            return torch.zeros_like(raw)
        value = (1 + scale * torch.tanh(raw)).clamp(.05, 1).mean((-2, -1), keepdim=True)
        normalized = ((value - 1) / scale).clamp(-1 + 1e-6, 1 - 1e-6)
        return torch.atanh(normalized).expand_as(raw)

    handle = gate.gate_head.register_forward_hook(replace_raw)
    try:
        yield
    finally:
        handle.remove()


def gate_stats(gate):
    g = gate.last_gate.detach().float()
    mean = float(g.mean())
    return {'mean': mean, 'std': float(g.std(unbiased=False)),
            'cv': float(g.std(unbiased=False)) / max(abs(mean), 1e-12),
            'min': float(g.min()), 'max': float(g.max()),
            'fraction_exactly_one': float((g == 1).float().mean()),
            'fraction_at_lower_bound': float((g == .05).float().mean()),
            'scale': float(gate.gate_scale.detach())}


def load_panel():
    path = ROOT / 'manifests/rain200l_v1/pairs.jsonl'
    if sha256(path) != MANIFEST_HASH:
        raise ValueError('Manifest changed')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    dev = {}
    for row in sorted(rows, key=lambda r: int(r['sample_id'].split('/')[1])):
        if row['project_split'] == 'dev':
            dev.setdefault(row['scene_id'], row)
    panel = list(dev.values())
    if len(panel) != 30:
        raise ValueError('Expected the fixed 30-scene development panel')
    return panel


def compare_rows(rows, left_name, left_mode, right_name, right_mode):
    left = {r['scene_id']: r for r in rows if r['name'] == left_name and r['mode'] == left_mode}
    right = {r['scene_id']: r for r in rows if r['name'] == right_name and r['mode'] == right_mode}
    if set(left) != set(right):
        raise ValueError('Comparison must be paired on scene identity')
    return paired_summary([left[s]['psnr'] - right[s]['psnr'] for s in sorted(left)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a fresh audit output')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    panel = load_panel()
    data = []
    for row in panel:
        if row['project_split'] != 'dev':
            raise ValueError('Only development rows may be opened')
        root = ROOT / 'datasets/Rain200L'
        for kind, key in [('input', 'input_path'), ('gt', 'gt_path')]:
            if sha256(root / row[key]) != row[kind]['sha256']:
                raise ValueError('Image hash changed')
        data.append((row, read_rgb(root / row['input_path']), read_rgb(root / row['gt_path']).astype(np.float32)/255))
    args.output.mkdir(parents=True)
    config = {**provenance(), 'device': str(device), 'purpose': 'Read-only checkpoint and gate audit',
              'manifest_sha256': MANIFEST_HASH, 'allow_tf32_matmul': False, 'allow_tf32_cudnn': False,
              'protocol': 'continuous RGB, same full-image padding/clamp as training validation',
              'checkpoints': {}, 'panel': [r['sample_id'] for r in panel],
              'sealed_test_used': False, 'new_training_updates': 0}
    write_json(args.output / 'config.json', config)
    rows = []
    start = time.perf_counter()
    forwards = 0
    for name, run in RUNS.items():
        model = build_model().eval()
        gated = name.startswith(('t1_', 't2_'))
        gate = install_gate(model, name.startswith('t2_')) if gated else None
        checkpoint = ROOT / 'runs' / run / 'best.pth'
        report = load_checkpoint(model, checkpoint)
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        config['checkpoints'][name] = {**report, 'step': saved['step'], 'saved_best_psnr': saved['best_psnr'],
                                       'saved_keys': list(saved)}
        del saved
        model.to(device).eval()
        for index, (row, image, gt) in enumerate(data):
            outputs = {}
            for mode in (['native', 'off', 'constant', 'shift'] if gated else ['native']):
                if gated:
                    with gate_intervention(gate, mode):
                        prediction, _ = predict(model, image)
                else:
                    prediction, _ = predict(model, image)
                forwards += 1
                mse, psnr = mse_psnr(prediction, gt, 1)
                result = {'name': name, 'mode': mode, 'sample_id': row['sample_id'], 'scene_id': row['scene_id'],
                          'mse': mse, 'psnr': psnr}
                if gated and mode == 'native':
                    result['gate'] = gate_stats(gate)
                outputs[mode] = prediction
                result['maxabs_vs_native'] = float(np.abs(prediction - outputs['native']).max())
                rows.append(result)
            if gated:
                difference = float(np.abs(outputs['constant'] - outputs['off']).max())
                if difference > 1e-5:
                    raise AssertionError(f'Constant gate changed normalized attention: {difference}')
            if (index+1) % 10 == 0:
                print(name, index+1, 'scenes, forwards', forwards, flush=True)
        write_json(args.output / (name + '.json'), [r for r in rows if r['name'] == name])
        del gate, model
    write_json(args.output / 'config.json', config)
    summary = {'scope': 'post-hoc fixed 30-scene dev audit; no independent final-test claim',
               'n_scenes': 30, 'statistics': 'pointwise paired percentile scene bootstrap; 10000 draws; no multiplicity correction',
               'native_means': {}, 'versus_frozen_baseline': {}, 'gate_effects': {}, 'T2_minus_T1': {}}
    for name in RUNS:
        native = [r for r in rows if r['name'] == name and r['mode'] == 'native']
        summary['native_means'][name] = float(np.mean([r['psnr'] for r in native]))
        summary['versus_frozen_baseline'][name] = compare_rows(rows, name, 'native', 'baseline49k', 'native')
        if name.startswith(('t1_', 't2_')):
            summary['gate_effects'][name] = {
                'native_minus_off_psnr': compare_rows(rows, name, 'native', name, 'off'),
                'native_minus_shift_psnr': compare_rows(rows, name, 'native', name, 'shift'),
                'native_minus_constant_psnr': compare_rows(rows, name, 'native', name, 'constant'),
                'max_output_change_off': max(r['maxabs_vs_native'] for r in rows if r['name']==name and r['mode']=='off'),
                'gate_mean_stats': {k: float(np.mean([r['gate'][k] for r in native])) for k in native[0]['gate']},
                'gate_constant_one_scenes': sum(r['gate']['fraction_exactly_one'] == 1 for r in native),
            }
    for seed in ['100', '101']:
        summary['T2_minus_T1'][seed] = compare_rows(rows, 't2_s'+seed, 'native', 't1_s'+seed, 'native')
    write_json(args.output / 'summary.json', summary)
    write_json(args.output / 'completion.json', {'status': 'complete', 'forwards': forwards,
               'wall_seconds': time.perf_counter()-start, 'sealed_test_used': False, 'new_training_updates': 0,
               'script_sha256': sha256(Path(__file__))})
    with (args.output / 'scores.csv').open('w') as file:
        writer = csv.DictWriter(file, fieldnames=['name', 'mode', 'sample_id', 'scene_id', 'mse', 'psnr', 'maxabs_vs_native'])
        writer.writeheader()
        writer.writerows({k: r[k] for k in writer.fieldnames} for r in rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
