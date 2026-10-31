"""Review the completed controlled baseline before diagnostic interventions."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from common import ROOT, build_model, load_checkpoint, predict, read_rgb, sha256, to_uint8, write_json

os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'cache/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    run = ROOT/'runs/m3_baseline_rain200l_v2_seed100'
    out = ROOT/'runs/m3_baseline_review_2026-10-31'
    out.mkdir(exist_ok=False)
    updates = list(map(json.loads, (run/'updates.jsonl').read_text().splitlines()))
    assert [r['update'] for r in updates] == list(range(31, 50001))
    assert all(np.isfinite([r['l1'], r['gradient_norm_before_clip'], r['lr_after_update']]).all() for r in updates)
    validation = [(int(p.stem.split('_')[1]), json.loads(p.read_text())['mean_rgb_float_psnr'])
                  for p in run.glob('dev_*.json')]
    validation.sort()
    best_step, best_psnr = max(validation, key=lambda x: x[1])
    assert len(validation) == 50 and best_step == 49000
    scores = list(csv.DictReader((run/'best_dev_metrics/per_image.csv').open()))
    assert len(scores) == 180 and len({s['scene_id'] for s in scores}) == 30
    assert sha256(run/'best.pth') == '46b4ef422a2729af2ecb53fc8770afceff6894702fd457a894562712b7c5e72a'
    gains = np.array([float(s['rgb_psnr'])-float(s['input_rgb_psnr']) for s in scores])
    window = lambda lo, hi: float(np.mean([r['l1'] for r in updates if lo <= r['update'] <= hi]))
    summary = {'status': 'review_passed_for_frozen_diagnostics', 'all_49970_formal_updates_contiguous_and_finite': True,
               'best_update': best_step, 'best_panel_psnr': best_psnr,
               'panel_psnr_gain_40000_to_50000': dict(validation)[50000]-dict(validation)[40000],
               'panel_psnr_gain_45000_to_50000': dict(validation)[50000]-dict(validation)[45000],
               'mean_l1_updates_31_1000': window(31, 1000), 'mean_l1_updates_49001_50000': window(49001, 50000),
               'dev_input_to_output_psnr_gain_min_mean_max': [float(gains.min()), float(gains.mean()), float(gains.max())],
               'dev_images_improved': int((gains>0).sum()),
               'checkpoint_sha256': sha256(run/'best.pth'),
               'limitation': 'One seed, 128 patch, finite 50000-update budget; improving late curve is not proof of full convergence; developer-selected checkpoint uses dev, not independent final evaluation.'}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), constrained_layout=True)
    axes[0].plot(*zip(*validation)); axes[0].set(xlabel='Update', ylabel='30-scene dev RGB PSNR (dB)')
    axes[1].plot([r['update'] for r in updates][::100], [r['l1'] for r in updates][::100], alpha=.35)
    smooth = [(i, window(i-999, i)) for i in range(2000, 50001, 1000)]
    axes[1].plot(*zip(*smooth)); axes[1].set(xlabel='Update', ylabel='Training L1 (sample / 1000-step mean)')
    for ax in axes: ax.grid(alpha=.2)
    fig.savefig(out/'training_curves.pdf'); fig.savefig(out/'training_curves.png', dpi=160); plt.close(fig)
    rows = list(map(json.loads, (ROOT/'manifests/rain200l_v1/pairs.jsonl').read_text().splitlines()))
    dev = {r['sample_id']:r for r in rows if r['project_split']=='dev'}
    reps = {}
    for row in sorted(dev.values(), key=lambda r:int(r['sample_id'].split('/')[-1])):
        reps.setdefault(row['scene_id'], row)
    selected = list(reps.values())[:8]
    worst = min(scores, key=lambda s:float(s['rgb_psnr']))
    if worst['sample_id'] not in {r['sample_id'] for r in selected}: selected.append(dev[worst['sample_id']])
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    model = build_model(); load_checkpoint(model, run/'best.pth'); model.cuda()
    canvas = Image.new('RGB', (4*240, len(selected)*180), 'white'); draw = ImageDraw.Draw(canvas)
    for i, row in enumerate(selected):
        a = read_rgb(ROOT/'datasets/Rain200L'/row['input_path'])
        b = read_rgb(ROOT/'datasets/Rain200L'/row['gt_path'])
        prediction, _ = predict(model, a)
        error = np.clip(np.abs(prediction-b.astype(np.float32)/255)*10, 0, 1)
        for j, (title, image) in enumerate(zip(('rain', 'baseline', 'GT', 'abs error x10'), (a, to_uint8(prediction), b, to_uint8(error)))):
            tile = Image.fromarray(image); tile.thumbnail((236, 154))
            canvas.paste(tile, (j*240, i*180+22)); draw.text((j*240+3, i*180+3), f"{row['sample_id']} {title}", fill='black')
    canvas.save(out/'development_review.jpg', quality=92)
    summary['visual_review_sample_ids'] = [r['sample_id'] for r in selected]
    summary['visual_selection_rule'] = 'first8 numeric independent dev scenes plus worst PSNR image (failure inspection only, never method selection)'
    write_json(out/'review.json', summary)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__': main()
