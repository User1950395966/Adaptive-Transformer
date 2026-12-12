"""Independent arithmetic from completed per-image CSVs; no model imports."""
import csv
import json
import math
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location

import numpy as np

METRICS = ('lpips', 'psnr', 'ssim', 'mse')
COMMON = ('z_first108_hash', 'B_hash', 'Y_hash', 'descriptors_hash')


def load_rules(path):
    spec = spec_from_file_location('e5_protocol_rules', path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_json(path):
    return json.loads(path.read_text())


def image_table(path):
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    cached = {r['sample_id']: (r['scene_id'], *[float(r[m]) for m in METRICS]) for r in rows}
    assert len(rows) == len(cached) == 180 and sorted(Counter(r[0] for r in cached.values()).values()) == [6]*30
    assert all(math.isfinite(v) for r in cached.values() for v in r[1:])
    return cached


def scene_table(table):
    from statistics import fmean
    groups = {}
    for sid in sorted(table):
        scene, *values = table[sid]
        groups.setdefault(scene, []).append(values)
    return {sid: list(map(fmean, zip(*groups[sid]))) for sid in sorted(groups)}


def compare(current, reference, spec):
    ca, rb = image_table(current), image_table(reference)
    assert ca.keys() == rb.keys() and all(ca[k][0] == rb[k][0] for k in ca)
    a, b = scene_table(ca), scene_table(rb)
    ids = np.random.default_rng(spec['bootstrap']['seed']).integers(0, 30, (spec['bootstrap']['draws'], 30))
    xs = np.array(list(a.values())).T
    ys = np.array(list(b.values())).T
    result = {}
    for i, metric in enumerate(METRICS):
        x, y = xs[i], ys[i]
        relative = metric in ('lpips', 'mse')
        assert not relative or (y > 0).all()
        draw = x[ids].mean(1)/y[ids].mean(1)-1 if relative else (x-y)[ids].mean(1)
        point = x.mean()/y.mean()-1 if relative else (x-y).mean()
        per_image = {k: ca[k][i+1]-rb[k][i+1] for k in ca}
        adverse = lambda d: d > 0 if relative else d < 0
        result[metric] = dict(mu=float(x.mean()), ref_mu=float(y.mean()), point=float(point),
                              damaged_images=sum(adverse(d) for d in per_image.values()),
                              damaged_scenes=int(sum(adverse(d) for d in x-y)),
                              worst_10_images=sorted(per_image.items(), key=lambda v: v[1], reverse=relative)[:10],
                              **dict(zip(('q025', 'q05', 'q95', 'q975', 'q99'),
                                         map(float, np.quantile(draw, [.025, .05, .95, .975, .99])))))
    return result


def record(step, stats):
    lp, ps, ss, ms = [stats[m] for m in METRICS]
    return dict(step=step, lpips=lp['mu'], lpips_rel_T0=lp['point'], psnr_delta_T0=ps['point'],
                ssim_delta_T0=ss['point'], mse_rel_T0=ms['point'], lpips_rel_q95=lp['q95'],
                psnr_delta_q05=ps['q05'], ssim_delta_q05=ss['q05'], mse_rel_q95=ms['q95'])


def replay_barrier(root, t0, step, spec, rules):
    histories, metrics, deltas = {}, {}, {}
    for seed in spec['seeds']:
        history, observations, changes = [], {}, {}
        for t in range(5000, step+1, spec['observation']['interval']):
            folder = root / 'evaluation/E5_A/0' / str(seed) / str(t)
            evidence = compare(folder / 'whole_per_image.csv', t0, spec)
            prior = observations.get(t-500)
            observations[t] = evidence
            history.append(record(t, evidence))
            if prior:
                changes[t] = {m: abs(evidence[m]['mu']/prior[m]['mu'] - 1) for m in METRICS}
        histories[str(seed)], metrics[str(seed)], deltas[str(seed)] = history, observations, changes
    decision = rules.decide_base(histories, spec)
    assert not decision.get('would_have_stopped_earlier'), 'Training advanced past the first admitted point'
    return dict(step=step, decision=decision, histories=histories, against_T0=metrics, adjacent_relative_changes=deltas)


def pixel_pass(stats, spec):
    q = spec['joint_quality']; i = q['intervals']
    return (stats['psnr']['point'] >= q['PSNR_delta_min'] and stats['psnr']['q05'] > i['PSNR_q05_min_exclusive']
            and stats['ssim']['point'] >= q['SSIM_delta_min'] and stats['ssim']['q05'] > i['SSIM_q05_min_exclusive']
            and stats['mse']['point'] <= q['MSE_ratio_minus_one_max'] and stats['mse']['q95'] < i['MSE_q95_max_exclusive'])


def prior_decision(root, t0, base, spec, rules):
    candidates = {c: {} for c in ('R', 'S', 'RS')}
    contrasts, control, pairing = [], {}, []
    for seed in spec['seeds']:
        dirs = {c: root / 'evaluation/E5_B' / c / str(seed) / str(base+500) for c in ('0', 'R', 'S', 'RS')}
        native = {c: d/'whole_per_image.csv' for c, d in dirs.items()}
        control[seed] = compare(native['0'], root/f'evaluation/E5_A/0/{seed}/{base}/whole_per_image.csv', spec)
        logs = {}
        for c in dirs:
            with (root/f'E5_B/{c}/{seed}/training.csv').open() as f:
                logs[c] = list(csv.DictReader(f))
            assert [int(r['step']) for r in logs[c]] == list(range(base+1, base+501))
            assert all(all(a[k] == b[k] for k in COMMON)
                       for a, b in zip(logs['0'], logs[c]))
            pairing.append(dict(seed=seed, condition=c, batches=500, common_hashes_match=True))
        for cname in spec['B_gain']['five_contrasts']:
            c, ref = cname.split('-')
            stats = compare(native[c], native[ref], spec)
            lp = stats['lpips']
            practical = rules.prior_gain_point(lp['mu'], lp['ref_mu'])
            interval = lp['q99'] < 0
            contrast = dict(seed=seed, contrast=cname, stats=stats, gain=-lp['point'], practical_pass=practical,
                            q99_pass=interval, strong_margin=lp['q99'] < -.0025, pixel_pass=pixel_pass(stats, spec))
            contrasts.append(contrast)
            if ref != '0':
                continue
            ab = compare(native[c], t0, spec)
            quality = rules.joint_quality(record(base+500, ab), spec)
            eval_summary = read_json(dirs[c]/'summary.json')
            slots = {'r': 'rain', 's': 'structure'}
            usage = eval_summary['usage']
            assert set(usage) == {x.lower() for x in c}
            training = read_json(root/f'E5_B/{c}/{seed}/restoration.json')
            learn = all(float(logs[c][0][f'{slots[s]}_grad_l2']) > 0
                        and float(logs[c][0][f'{slots[s]}_delta_l2']) > 0
                        and float(logs[c][0][f'{slots[s]}_exp_avg_sq_l2']) > 0
                        and float(logs[c][-1][f'{slots[s]}_weight_l2']) > 0 and usage[s]['pass'] for s in usage)
            candidates[c][seed] = dict(contrast=contrast, against_T0=ab, quality=quality, usage=usage,
                                       state_restoration=training['status'], learned_and_used=learn,
                                       eligible=bool(practical and interval and contrast['pixel_pass'] and quality['joint_pass']
                                                     and learn and training['status']=='pass'))
    eligible = [c for c, records in candidates.items() if all(s['eligible'] for s in records.values())]
    return dict(status='eligible_candidates' if eligible else 'no_eligible_candidate', base_step=base, eligible=eligible,
                candidates=candidates, contrasts=contrasts, B0_vs_G=control, pairing=pairing, C_executed=False)
