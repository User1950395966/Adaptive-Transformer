"""Derive scene-level paired bootstrap intervals for a completed E1 run."""
import argparse, json
from pathlib import Path
import numpy as np


NAMES = ['input_residual_proxy', 'feature_probe', 'constant_train_target_mean', 'spatial_block_shuffle']
METRICS = ['spearman_mean', 'top20_hit_mean', 'cross_rain_rank_spearman']


def main():
    p = argparse.ArgumentParser(); p.add_argument('--run', type=Path, required=True); args = p.parse_args()
    summary = json.loads((args.run / 'summary.json').read_text())
    scenes = sorted(summary['scene_summary'])
    rng = np.random.default_rng(20261116)
    out = {'bootstrap_replicates': 10000, 'seed': 20261116, 'independent_unit': 'clean_scene', 'scenes': len(scenes), 'sources': {}}
    arrays = {n: {m: np.array([summary['scene_summary'][s][n][m] for s in scenes], dtype=np.float64) for m in METRICS} for n in NAMES}
    ix = rng.integers(0, len(scenes), size=(10000, len(scenes)))
    for n in NAMES:
        out['sources'][n] = {}
        for m in METRICS:
            a = arrays[n][m]
            means = a[ix].mean(1)
            out['sources'][n][m] = {'mean': float(a.mean()), 'ci95': [float(np.quantile(means, .025)), float(np.quantile(means, .975))]}
    out['paired_differences'] = {}
    for n in ['input_residual_proxy', 'constant_train_target_mean', 'spatial_block_shuffle']:
        out['paired_differences']['feature_probe_minus_' + n] = {}
        for m in METRICS:
            d = arrays['feature_probe'][m] - arrays[n][m]
            means = d[ix].mean(1)
            out['paired_differences']['feature_probe_minus_' + n][m] = {'mean': float(d.mean()), 'ci95': [float(np.quantile(means, .025)), float(np.quantile(means, .975))]}
    (args.run / 'bootstrap.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out, indent=2))


if __name__ == '__main__': main()
