"""Bounded CPU pilot on frozen dev samples; pretrained transfer exploration."""
import argparse
import csv
import json
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from capture_attention import capture_attention
from common import ROOT, build_model, load_checkpoint, predict, provenance, read_rgb, sha256, to_uint8, write_json
from metrics import evaluate


def deletion_masks(scores, head, n_delete, seed):
    """Ranks fixed from unmodified pass, with random and amplitude-stratified controls."""
    shape = scores['h'].shape
    channels = shape[-1]
    result = []

    def append(name, ids):
        mask = torch.ones(shape, dtype=torch.bool)
        mask[:, head, ids] = False
        result.append((name, mask, ids.tolist()))

    for score in ('h', 'u', 'a'):
        ranking = torch.argsort(scores[score][0, head], stable=True)
        append(score+'_top', ranking[-n_delete:])
        append(score+'_bottom', ranking[:n_delete])
    gen = torch.Generator().manual_seed(seed)
    for repeat in range(5):
        append(f'random_{repeat}', torch.randperm(channels, generator=gen)[:n_delete])
    # Three equal-count amplitude strata; preserve h_top deletion counts per stratum.
    strata = torch.tensor_split(torch.argsort(scores['a'][0, head], stable=True), 3)
    target = result[0][2]
    counts = [sum(int(j) in target for j in stratum) for stratum in strata]
    for repeat in range(5):
        ids = torch.cat([s[torch.randperm(len(s), generator=gen)[:n]] for s, n in zip(strata, counts)])
        append(f'amplitude_matched_random_{repeat}', ids)
    return result


def concentration(values, k):
    values = values.double()
    denominator = float(values.sum())
    return float(values.sort(descending=True).values[:k].sum()) / denominator if denominator > 0 else 0.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--selection', type=Path, default=ROOT/'manifests/rain200l_v1/pilot_selection.json')
    p.add_argument('--manifest', type=Path, default=ROOT/'manifests/rain200l_v1/pairs.jsonl')
    p.add_argument('--root', type=Path, default=ROOT/'datasets/Rain200L')
    p.add_argument('--weights', type=Path, default=ROOT/'checkpoints/official/rainStreak_ASTv2_user.pth')
    p.add_argument('--output', type=Path, default=ROOT/'runs/m4_cpu_pilot_v1')
    p.add_argument('--layer', default='decoder_level3.0.attn')
    p.add_argument('--head', type=int, default=0)
    p.add_argument('--delete-fraction', type=float, default=.25)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a fresh run directory; no silent reruns')
    selection = json.loads(args.selection.read_text())
    if selection['manifest_sha256'] != sha256(args.manifest):
        raise ValueError('Manifest changed after selection')
    rows = selection['rows']
    manifest = {r['sample_id']:r for r in map(json.loads, args.manifest.read_text().splitlines())}
    if not 1 <= len(rows) <= 4 or len({r['scene_id'] for r in rows}) != len(rows):
        raise ValueError('CPU pilot requires 1–4 independent dev scenes')
    for row in rows:
        if row != manifest[row['sample_id']] or row['project_split'] != 'dev':
            raise ValueError('Pilot only reads frozen development rows')
    if not 0 < args.delete_fraction < 1:
        raise ValueError('Deletion fraction must be between zero and one')
    torch.set_num_threads(2)
    model = build_model()
    checkpoint = load_checkpoint(model, args.weights)
    args.output.mkdir(parents=True)
    config = {**provenance(), 'checkpoint':checkpoint, 'manifest_sha256':sha256(args.manifest),
              'selection_sha256':sha256(args.selection), 'samples':[r['sample_id'] for r in rows],
              'layer':args.layer, 'head':args.head, 'delete_fraction':args.delete_fraction,
              'seed':20261029, 'threads':2, 'full_image':True,
              'planned_forwards':len(rows)*18,
              'amplitude_control':'3 equal-count amplitude strata, matching h_top deletion counts; coarse matching only',
              'study_status':'exploratory SPAD-pretrained -> Rain200L dev transfer; not a controlled Rain200L-trained baseline',
              'no_gt_reliability_or_final_test_used':True}
    write_json(args.output/'config.json',config)
    results, baselines, stats = [], [], []
    for sample_index, row in enumerate(rows):
        for kind,pathkey in (('input','input_path'),('gt','gt_path')):
            if sha256(args.root/row[pathkey]) != row[kind]['sha256']:
                raise ValueError('Image changed after audit')
        image, gt = read_rgb(args.root/row['input_path']), read_rgb(args.root/row['gt_path']).astype(np.float32)/255.
        start = time.perf_counter()
        baseline, padding = predict(model,image)
        seconds = time.perf_counter()-start
        metrics = evaluate(baseline, gt, 'project_rgb_float')
        y8 = evaluate(to_uint8(baseline), to_uint8(gt), 'official_y8')
        baselines.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],**metrics,
                          'y8_psnr':y8['psnr'],'y8_ssim':y8['ssim'],'cpu_seconds':seconds,**padding})
        captured = {}
        with capture_attention(model,[args.layer],captured):
            observed, _ = predict(model,image)
        if not np.array_equal(observed,baseline):
            raise AssertionError('Read-only capture changed trained model output')
        record = captured[args.layer]
        channels = record['h'].shape[-1]
        n_delete = max(1,math.ceil(args.delete_fraction*channels))
        if n_delete >= channels:
            raise ValueError('Deletion removes entire head')
        h, u, a = (record[key][0,args.head] for key in ('h','u','a'))
        b = record['B'][0,args.head]
        stats.append({'sample_id':row['sample_id'],'channels':channels,'deleted':n_delete,'retained':channels-n_delete,
                      'h':h.tolist(),'u':u.tolist(),'a':a.tolist(),
                      'A0_top25_column_mass':concentration(h,n_delete),
                      'B_abs_top25_column_mass':concentration(b.abs().mean(-2),n_delete),
                      'u_top25_mass':concentration(u,n_delete),
                      'B_negative_fraction':float((b<0).float().mean()),
                      'capture_max_abs_difference':float(np.abs(observed-baseline).max()),
                      'L_min':float(record['L'].min()),'L_max':float(record['L'].max())})
        Image.fromarray(to_uint8(baseline)).save(args.output/(row['sample_id'].replace('/','_')+'_baseline.png'))
        print('BASELINE',row['sample_id'],f'{seconds:.2f}s',metrics,flush=True)
        masks = deletion_masks(record,args.head,n_delete,20261029+sample_index)
        del captured, record
        for name,mask,deleted in masks:
            start=time.perf_counter()
            with capture_attention(model,[args.layer],None,masks={args.layer:mask}):
                modified,_=predict(model,image)
            elapsed=time.perf_counter()-start
            score=evaluate(modified,gt,'project_rgb_float')
            results.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'strategy':name,
                            'deleted_indices':json.dumps(deleted),'channels':channels,'deleted_count':n_delete,
                            **score,'delta_mse':score['mse']-metrics['mse'],
                            'delta_psnr':score['psnr']-metrics['psnr'],'delta_ssim':score['ssim']-metrics['ssim'],
                            'cpu_seconds':elapsed})
            with (args.output/'interventions.csv').open('w') as f:
                writer=csv.DictWriter(f,fieldnames=list(results[0]));writer.writeheader();writer.writerows(results)
            print(row['sample_id'],name,'delta_mse',results[-1]['delta_mse'],f'{elapsed:.2f}s',flush=True)
        write_json(args.output/'baselines.json',baselines)
        write_json(args.output/'attention_statistics.json',stats)
    write_json(args.output/'completion.json',{'status':'complete','samples':len(baselines),
               'intervention_forwards':len(results),'total_forwards':len(results)+2*len(baselines),
               'interpretation':'pilot only; no method, layer or budget chosen; two scenes cannot support general mechanism claims'})


if __name__ == '__main__':
    main()
