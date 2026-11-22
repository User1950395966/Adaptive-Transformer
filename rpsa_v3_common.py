"""Locked RPSA v3 constructs and scene-level audit primitives."""
import csv
import json
import random
import subprocess
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import rankdata

from common import ROOT, build_model, load_checkpoint, pad_input, read_rgb, sha256, write_json
from rpsa_common import load_rows
from rpsa_model import PriorPredictor, prior_maps, state_hash

RUN = ROOT / 'runs/rpsa_v3_20261120'
OLD = ROOT / 'runs/rpsa_v2_20261117/P1_corrected'
CHECKPOINT = ROOT / 'runs/m3_baseline_rain200l_v2_seed100/best.pth'
DATA = ROOT / 'datasets/Rain200L'
SEED = 20261119
STRUCTURE_SEED = 20261120
ANCHORS = [0, 7, 56, 63]


def setup(seed=SEED):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    warnings.filterwarnings('ignore', message='Plan failed with a cudnnException')


def receipt(stage, seed=SEED):
    return {'stage': stage, 'code_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'source_sha256': {p.name: sha256(p) for p in Path(__file__).parent.glob('rpsa_v3*.py')},
            'checkpoint_sha256': sha256(CHECKPOINT),
            'manifest_sha256': sha256(ROOT / 'manifests/rain200l_v1/pairs.jsonl'),
            'seed': seed, 'device': torch.cuda.get_device_name(0), 'torch': torch.__version__,
            'precision': 'FP32', 'matmul_tf32': False, 'cudnn_tf32': False,
            'sealed_test_used': False, 'sealed_test_images_read': 0,
            'warnings': ['Known Torch 2.3/cuDNN execution-plan fallback warning is filtered; no precision fallback.']}


def image(row, kind):
    return torch.from_numpy(read_rgb(DATA / row[kind + '_path']).astype(np.float32) / 255).permute(2, 0, 1)[None]


def residual_target(x, y, thresholds):
    r = ((x - y).abs().mean(1, True) / thresholds['tau_r']).clamp(0, 1)
    mu = F.avg_pool2d(r, 3, 1, 1)
    std = (F.avg_pool2d(r.square(), 3, 1, 1) - mu.square()).clamp_min(0).sqrt()
    return r, (std / thresholds['tau_u']).clamp(0, 1)


def sobel(x):
    # Absolute gradients per RGB channel THEN channel mean, as prescribed.
    k = x.new_tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])[None, None] / 8
    gx = F.conv2d(x, k.expand(x.shape[1], 1, 3, 3), padding=1, groups=x.shape[1])
    gy = F.conv2d(x, k.transpose(-1, -2).expand(x.shape[1], 1, 3, 3), padding=1, groups=x.shape[1])
    return (gx.abs() + gy.abs()).mean(1, True)


class StructurePredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(97, 1, 1)

    def forward(self, feat, edge):
        return torch.sigmoid(self.proj(torch.cat([feat, F.interpolate(edge, size=feat.shape[-2:], mode='area')], 1)))


def models():
    model = build_model(seed=None).cuda().eval().requires_grad_(False)
    load_checkpoint(model, CHECKPOINT)
    predictor = PriorPredictor(96).cuda().eval().requires_grad_(False)
    predictor.load_state_dict(torch.load(OLD / 'predictor.pth', map_location='cuda', weights_only=False)['params'])
    feat = {}
    handle = model.decoder_level2[0].attn.register_forward_pre_hook(lambda m, inp: feat.update(x=inp[0].detach()))
    return model, predictor, feat, handle


def config():
    return json.loads((OLD / 'config.json').read_text())


def array(t):
    return t.detach().cpu().numpy()[0, 0]


def up(t, shape):
    return F.interpolate(t, size=shape, mode='bilinear', align_corners=False)


def corr(a, b, rank=True):
    a = np.asarray(a).ravel().astype(np.float64)
    b = np.asarray(b).ravel().astype(np.float64)
    if rank:
        a, b = rankdata(a), rankdata(b)
    a -= a.mean()
    b -= b.mean()
    den = np.sqrt(np.dot(a, a) * np.dot(b, b))
    return float(np.dot(a, b) / den) if den > 0 else 0.


def topmask(a, q=.2):
    a = np.asarray(a)
    n = max(1, int(round(a.size * q)))
    # Stable pixel-index tie rule; constant controls use analytic expected overlap.
    inds = np.argsort(-a.ravel(), kind='stable')[:n]
    mask = np.zeros(a.size, bool)
    mask[inds] = True
    return mask.reshape(a.shape)


def shuffle(a, seed=SEED):
    h, w = a.shape
    z = np.pad(a, ((0, (-h) % 8), (0, (-w) % 8)), mode='reflect')
    nh, nw = z.shape[0] // 8, z.shape[1] // 8
    bl = z.reshape(nh, 8, nw, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    bl = bl[np.random.default_rng(seed).permutation(len(bl))]
    return bl.reshape(nh, nw, 8, 8).transpose(0, 2, 1, 3).reshape(z.shape)[:h, :w]


def spatial(a):
    a = np.asarray(a, np.float64)
    grad = .5 * (np.mean(np.diff(a, axis=0)**2) + np.mean(np.diff(a, axis=1)**2))
    power = np.abs(np.fft.fft2(a - a.mean()))**2
    fy, fx = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing='ij')
    high = np.sqrt(fx*fx + fy*fy) >= .125
    return {'variance': float(np.var(a)), 'gradient_energy': float(grad),
            'high_frequency_ratio': float(power[high].sum() / power.sum()) if power.sum() > 1e-20 else 0.}


def map_metrics(pred, target, constant=False):
    pred, target = np.asarray(pred), np.asarray(target)
    out = {'spearman': corr(pred, target), 'pearson': corr(pred, target, False),
           'mae': float(np.abs(pred-target).mean())}
    for q in (.1, .2, .3):
        hit = q if constant else float((topmask(pred, q) & topmask(target, q)).sum() / topmask(target, q).sum())
        out[f'hit{int(q*100)}'] = hit
    h = out['hit20']
    out.update(jaccard20=h/(2-h), dice20=h)
    out['high_low_target'] = 0. if constant else float(target[topmask(pred)].mean() - target[topmask(-pred)].mean())
    bids = np.minimum((pred.clip(0, 1)*10).astype(int), 9)
    bins = []
    ece = 0.
    for i in range(10):
        mask = bids == i
        count = int(mask.sum())
        pm = float(pred[mask].mean()) if count else None
        tm = float(target[mask].mean()) if count else None
        gap = abs(pm-tm) if count else 0.
        ece += count/pred.size*gap
        bins.append({'bin': i, 'lo': i/10, 'hi': (i+1)/10, 'count': count,
                     'pred_mean': pm, 'target_mean': tm, 'abs_gap': gap})
    out['calibration_error10'] = float(ece)
    return out, bins


def boot(values):
    x = np.array(values, float)
    rng = np.random.default_rng(SEED)
    z = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return {'mean': float(x.mean()), 'lo95': float(np.quantile(z, .025)), 'hi95': float(np.quantile(z, .975)), 'resamples': 10000}


def csv_write(path, rows):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def group(rows, by=('scene_id',), exclude=('sample_id', 'pair_a', 'pair_b')):
    groups = {}
    for row in rows:
        key = tuple(row[k] for k in by)
        groups.setdefault(key, []).append(row)
    result = []
    for key, vals in groups.items():
        keys = [k for k,v in vals[0].items() if k not in by and k not in exclude and isinstance(v, (int,float,np.number))]
        result.append({**dict(zip(by,key)), **{k:float(np.mean([z[k] for z in vals])) for k in keys}})
    return result


def summarize(rows, by=()):
    out = {}
    if not by:
        return {k:boot([z[k] for z in rows]) for k,v in rows[0].items() if isinstance(v, (int,float,np.number))}
    for key in sorted({tuple(z[k] for k in by) for z in rows}):
        subset = [z for z in rows if tuple(z[k] for k in by) == key]
        out['/'.join(key)] = summarize(subset)
    return out


def tokens(x):
    # BCHW -> windows, heads, tokens, channels, preserving spatial and head axes.
    _, c, h, w = x.shape
    x = F.pad(x, (0,(-w)%8,0,(-h)%8), mode='reflect')
    hp, wp = x.shape[-2:]
    return x.reshape(1,4,c//4,hp//8,8,wp//8,8).permute(0,3,5,1,4,6,2).reshape(-1,4,64,c//4)


def scalar_tokens(x):
    h, w = x.shape[-2:]
    x = F.pad(x, (0,(-w)%8,0,(-h)%8), mode='reflect')
    hp, wp = x.shape[-2:]
    return x.reshape(hp//8,8,wp//8,8).permute(0,2,1,3).reshape(-1,64)


def select(score):
    rem = score.clone()
    rem[..., ANCHORS] = -torch.inf
    extra = rem.topk(20, -1).indices
    anchor = torch.tensor(ANCHORS, device=score.device).expand(*score.shape[:-1],4)
    return torch.cat([anchor, extra], -1)
