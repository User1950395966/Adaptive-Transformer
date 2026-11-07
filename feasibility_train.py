"""Short T0/T1/T2 feasibility training after M4 local counterfactual evidence."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ROOT, build_model, load_checkpoint, pad_input, provenance, sha256, write_json
from metrics import mse_psnr
from train import sample_batch, validate

CONFIG = ROOT / 'project/configs/baseline_rain200l_v2.json'
BASELINE_BEST = ROOT / 'runs/m3_baseline_rain200l_v2_seed100/best.pth'
MANIFEST = ROOT / 'manifests/rain200l_v1/pairs.jsonl'
TARGET_P95 = 0.09448242
LAYER_NAME = 'decoder_level2.0.attn'


def module_by_name(model, name):
    module = model
    for part in name.split('.'):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


class ConditionedAttention(nn.Module):
    """AST-v2 attention with an identity-initialized spatial gate."""
    def __init__(self, base, supervise=False):
        super().__init__()
        self.base = base
        dim = base.qkv.in_channels
        hidden = max(8, dim // 8)
        self.gate_head = nn.Sequential(
            nn.Conv2d(dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1))
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.zeros_(self.gate_head[-1].bias)
        self.gate_scale = nn.Parameter(torch.tensor(0.10))
        self.supervise = supervise
        self.last_gate = None

    def forward(self, x):
        b, c, h, w = x.shape
        qkv = self.base.qkv_dwconv(self.base.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        q = q.reshape(b, self.base.num_heads, c // self.base.num_heads, h * w)
        k = k.reshape(b, self.base.num_heads, c // self.base.num_heads, h * w)
        v = v.reshape(b, self.base.num_heads, c // self.base.num_heads, h * w)
        raw = self.gate_head(x)
        gate = 1.0 + self.gate_scale * torch.tanh(raw)
        gate = gate.clamp(0.05, 1.0)
        self.last_gate = gate
        weight = torch.sqrt(0.05 + 0.95 * gate).flatten(2).unsqueeze(1)
        q = F.normalize(q * weight, dim=-1)
        k = F.normalize(k * weight, dim=-1)
        attn = (q @ k.transpose(-2, -1).contiguous()) * self.base.temperature
        attn0 = attn.softmax(dim=-1)
        attn1 = self.base.relu(attn) ** 2
        attn1 = F.gelu(attn1) * attn1
        x_att = self.base.att_ca(attn1.permute(0, 3, 1, 2))
        scale, shift = x_att.permute(0, 2, 3, 1).chunk(2, dim=-1)
        out = (attn0 * (1 + scale) + shift) @ v
        out = out.reshape(b, c, h, w)
        return self.base.project_out(out)


def install_gate(model, supervise):
    parent = model.decoder_level2[0]
    base = parent.attn
    if isinstance(base, ConditionedAttention):
        raise RuntimeError('gate already installed')
    parent.attn = ConditionedAttention(base, supervise=supervise)
    return parent.attn


def gate_target(x, y, out_hw):
    residual = F.avg_pool2d((x - y).abs().mean(1, keepdim=True), kernel_size=7, stride=1, padding=3)
    d = (residual / TARGET_P95).clamp(0, 1)
    # High-residual direction from the local counterfactual experiment.
    target = 1.0 - (1.0 - d)
    return F.interpolate(target, size=out_hw, mode='area')


def load_rows():
    rows = [json.loads(line) for line in MANIFEST.read_text().splitlines()]
    train_rows = [r for r in rows if r['project_split'] == 'train']
    dev = {}
    for row in sorted(rows, key=lambda r: int(r['sample_id'].split('/')[1])):
        if row['project_split'] == 'dev':
            dev.setdefault(row['scene_id'], row)
    return train_rows, list(dev.values())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('t0', 't1', 't2'), required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    p.add_argument('--steps', type=int, default=3000)
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--seed', type=int, default=None, help='Training/data seed; defaults to baseline config seed')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError('use a fresh output directory')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    if args.steps < 1 or args.steps > 3000:
        raise ValueError('feasibility budget is 1..3000 updates')
    config = json.loads(CONFIG.read_text())
    seed = config['seed'] if args.seed is None else args.seed
    if sha256(MANIFEST) != config['manifest_sha256']:
        raise ValueError('manifest changed')
    train_rows, dev_rows = load_rows()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    torch.manual_seed(seed); random.seed(seed)
    device = torch.device(args.device)
    model = build_model(seed).eval()
    checkpoint = load_checkpoint(model, BASELINE_BEST)
    gate = None
    identity_maxabs = None
    if args.mode in ('t1', 't2'):
        probe = torch.zeros(1, 3, 32, 32)
        with torch.inference_mode():
            baseline_probe = model(probe)
        gate = install_gate(model, supervise=args.mode == 't2')
        with torch.inference_mode():
            gated_probe = model(probe)
        identity_maxabs = float((baseline_probe - gated_probe).abs().max())
        if identity_maxabs > 2e-6:
            raise AssertionError(f'gate is not identity initialized: {identity_maxabs}')
    model = model.to(device).train()
    if args.smoke:
        patch, batch, accum = 32, 1, 1
    else:
        patch, batch, accum = config['patch_size'], config['batch_size'], config['gradient_accumulation']
    # New common short-run schedule; do not inherit the nearly-zero 50k end LR.
    lr = 1e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=config['weight_decay'], betas=tuple(config['betas']))
    steps = min(args.steps, 3) if args.smoke else args.steps
    rng = random.Random(seed)
    args.output.mkdir(parents=True)
    write_json(args.output / 'config.json', {**provenance(), 'mode': args.mode, 'seed': seed, 'device': str(device),
               'steps': steps, 'smoke': args.smoke, 'learning_rate': lr, 'patch': patch,
               'batch': batch, 'accumulation': accum, 'base_checkpoint': checkpoint,
               'layer': LAYER_NAME, 'aux_weight': 0.05 if args.mode == 't2' else 0.0, 'identity_maxabs': identity_maxabs,
               'sealed_test_used': False})
    log = (args.output / 'updates.jsonl').open('w')
    start = time.perf_counter(); best = -float('inf'); best_step = 0
    for step in range(1, steps + 1):
        optimizer.zero_grad(set_to_none=True); total = 0.; aux_total = 0.
        for _ in range(accum):
            x, y = sample_batch(train_rows, ROOT / 'datasets/Rain200L', batch, patch, rng)
            x, y = x.to(device), y.to(device)
            prediction = model(x)
            loss = F.l1_loss(prediction, y)
            aux = torch.zeros((), device=device)
            if args.mode == 't2':
                if gate is None or gate.last_gate is None:
                    raise RuntimeError('missing gate output')
                target = gate_target(x, y, gate.last_gate.shape[-2:])
                aux = F.mse_loss(gate.last_gate, target)
                loss = loss + 0.05 * aux
            (loss / accum).backward(); total += float(loss.detach()) / accum; aux_total += float(aux.detach()) / accum
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm'])
        if not torch.isfinite(norm): raise ValueError('nonfinite gradients')
        optimizer.step()
        if step % 10 == 0 or args.smoke:
            entry={'step':step,'loss':total,'aux_loss':aux_total,'grad_norm':float(norm),'seconds':time.perf_counter()-start}
            log.write(json.dumps(entry)+'\n'); log.flush(); print(entry, flush=True)
        if not args.smoke and step % 500 == 0:
            psnr, per_image = validate(model, dev_rows, ROOT/'datasets/Rain200L', device)
            write_json(args.output/f'dev_{step}.json', {'mode':args.mode,'step':step,'mean_rgb_float_psnr':psnr,'per_image':per_image})
            if psnr > best:
                best, best_step = psnr, step
                torch.save({'params': model.state_dict(), 'mode': args.mode, 'step': step, 'best_psnr': best}, args.output/'best.pth')
            print({'validation_step':step,'psnr':psnr,'best':best}, flush=True)
    if args.smoke:
        psnr = None
    else:
        psnr, per_image = validate(model, dev_rows, ROOT/'datasets/Rain200L', device)
        write_json(args.output/'final_dev.json', {'mode':args.mode,'step':steps,'mean_rgb_float_psnr':psnr,'per_image':per_image})
        if psnr > best:
            torch.save({'params':model.state_dict(),'mode':args.mode,'step':steps,'best_psnr':psnr},args.output/'best.pth'); best,best_step=psnr,steps
    log.close()
    write_json(args.output/'completion.json', {'status':'smoke_passed' if args.smoke else 'complete','mode':args.mode,'steps':steps,'best_dev_psnr':best if np.isfinite(best) else None,'best_step':best_step,'sealed_test_used':False,'module_training_started':args.mode!='t0','wall_seconds':time.perf_counter()-start})


if __name__ == '__main__': main()
