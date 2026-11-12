"""Predeclared learnability check for a new centered spatial Q/K gate.

The 49k baseline backbone is frozen. This script measures whether the new head
receives useful gradients and produces nonconstant p/w, then runs at most 500
updates for each of two loss variants. It is not a method-training script.
"""
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import ROOT, build_model, load_checkpoint, provenance, sha256, write_json
from train import sample_batch, validate

CONFIG_PATH = ROOT/'project/configs/gate_learnability_v1.json'
MANIFEST = ROOT/'manifests/rain200l_v1/pairs.jsonl'
BASELINE = ROOT/'runs/m3_baseline_rain200l_v2_seed100/best.pth'
P95 = 0.094482421875
LAYER = 'decoder_level2.0.attn'
SEED = 20261113
EPSILON = 0.5


def module_by_name(model, name):
    module = model
    for part in name.split('.'):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


class CenteredSpatialGateAttention(nn.Module):
    """AST-v2 attention with p and centered positive modulation w."""
    def __init__(self, base, epsilon=EPSILON):
        super().__init__()
        self.base = base
        dim = base.qkv.in_channels
        hidden = max(8, dim//8)
        self.gate_head = nn.Sequential(nn.Conv2d(dim, hidden, 1), nn.GELU(), nn.Conv2d(hidden, 1, 1))
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.zeros_(self.gate_head[-1].bias)
        self.epsilon = float(epsilon)
        self.last_p = None
        self.last_w = None

    def forward(self, x):
        batch, channels, height, width = x.shape
        qkv = self.base.qkv_dwconv(self.base.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)
        channels_per_head = channels//self.base.num_heads
        q = q.reshape(batch, self.base.num_heads, channels_per_head, height*width)
        k = k.reshape(batch, self.base.num_heads, channels_per_head, height*width)
        v = v.reshape(batch, self.base.num_heads, channels_per_head, height*width)
        p = torch.sigmoid(self.gate_head(x))
        centered = p-p.mean(dim=(-2, -1), keepdim=True)
        w = torch.exp(self.epsilon*centered)
        self.last_p, self.last_w = p, w
        spatial_weight = torch.sqrt(w).flatten(2).unsqueeze(1)
        q = F.normalize(q*spatial_weight, dim=-1)
        k = F.normalize(k*spatial_weight, dim=-1)
        logits = (q @ k.transpose(-2, -1).contiguous())*self.base.temperature
        a0 = logits.softmax(dim=-1)
        branch = self.base.relu(logits)**2
        branch = F.gelu(branch)*branch
        modulation = self.base.att_ca(branch.permute(0, 3, 1, 2))
        scale, shift = modulation.permute(0, 2, 3, 1).chunk(2, dim=-1)
        output = (a0*(1+scale)+shift) @ v
        output = output.reshape(batch, channels, height, width)
        return self.base.project_out(output)


def install_gate(model):
    block = model.decoder_level2[0]
    if isinstance(block.attn, CenteredSpatialGateAttention):
        raise RuntimeError('gate already installed')
    gate = CenteredSpatialGateAttention(block.attn)
    block.attn = gate
    return gate


def load_rows():
    rows = list(map(json.loads, MANIFEST.read_text().splitlines()))
    train = [r for r in rows if r['project_split']=='train']
    dev = {}
    for row in sorted(rows, key=lambda r:int(r['sample_id'].split('/')[-1])):
        if row['project_split']=='dev': dev.setdefault(row['scene_id'], row)
    if len(train)!=1620 or len(dev)!=30: raise ValueError('unexpected split')
    return train, list(dev.values())


def gradient_norm(parameters):
    values=[p.grad.detach().float().norm() for p in parameters if p.grad is not None]
    return float(torch.stack(values).norm()) if values else 0.0


def parameter_hash(model):
    digest=hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode());digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def target_p(x, y, shape):
    residual=F.avg_pool2d((x-y).abs().mean(1, keepdim=True), kernel_size=7, stride=1, padding=3)
    return F.interpolate((residual/P95).clamp(0,1), size=shape[-2:], mode='area')


def stats(gate):
    p=gate.last_p.detach();w=gate.last_w.detach()
    return {'p_mean':float(p.mean()),'p_std':float(p.std()),'p_min':float(p.min()),'p_max':float(p.max()),
            'p_fraction_below_001':float((p<.01).float().mean()),'p_fraction_above_099':float((p>.99).float().mean()),
            'w_mean':float(w.mean()),'w_std':float(w.std()),'w_min':float(w.min()),'w_max':float(w.max()),
            'w_fraction_exact_one':float((w==1).float().mean())}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--device', choices=('cuda','cpu'), default='cuda')
    parser.add_argument('--output', type=Path, default=ROOT/'runs/gate_learnability_v1_20261113')
    parser.add_argument('--steps', type=int, default=500)
    parser.add_argument('--check-only', action='store_true', help='run identity/gradient checks without any optimizer update')
    args=parser.parse_args()
    if args.output.exists(): raise FileExistsError('use a fresh output directory')
    if args.device=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
    if args.steps<1 or args.steps>500: raise ValueError('steps must be 1..500')
    config=json.loads(CONFIG_PATH.read_text())
    if config['fixed_seed']!=SEED or config['formula']['epsilon']!=EPSILON: raise ValueError('config constants changed')
    if sha256(MANIFEST)!='c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214': raise ValueError('manifest changed')
    train_rows,dev_rows=load_rows()
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    args.output.mkdir(parents=True)
    root_meta={**provenance(),'device':args.device,'cuda_backend':{'matmul_tf32':False,'cudnn_tf32':False,'cudnn_deterministic':torch.backends.cudnn.deterministic},
               'config':config,'config_sha256':sha256(CONFIG_PATH),'manifest_sha256':sha256(MANIFEST),'checkpoint':sha256(BASELINE),'steps_each':args.steps}
    write_json(args.output/'config.json',root_meta)
    for mode in ('t1_reconstruction_only','t2_reconstruction_plus_proxy_p_supervision'):
        torch.manual_seed(SEED); random.seed(SEED)
        model=build_model(SEED).to(args.device).eval(); base_state_hash=parameter_hash(model)
        load_checkpoint(model,BASELINE)
        baseline_hash=parameter_hash(model)
        gate=install_gate(model).to(args.device)
        for parameter in model.parameters(): parameter.requires_grad=False
        for parameter in gate.gate_head.parameters(): parameter.requires_grad=True
        trainable=list(gate.gate_head.parameters())
        trainable_ids={id(parameter) for parameter in trainable}
        if any(parameter.requires_grad for parameter in model.parameters() if id(parameter) not in trainable_ids):
            raise AssertionError('backbone is not frozen')
        model.eval()
        rng=random.Random(SEED)
        x,y=sample_batch(train_rows,ROOT/'datasets/Rain200L',2,128,rng)
        x,y=x.to(args.device),y.to(args.device)
        with torch.no_grad(): baseline_out=model(x)
        # Reconstruct a pristine baseline for identity comparison.
        pristine=build_model(SEED).to(args.device).eval();load_checkpoint(pristine,BASELINE)
        with torch.no_grad(): pristine_out=pristine(x)
        identity_maxabs=float((baseline_out-pristine_out).abs().max())
        if identity_maxabs>2e-6: raise AssertionError(f'initial gate identity failed {identity_maxabs}')
        if gate.last_p is None or gate.last_w is None: raise AssertionError('gate stats missing')
        identity_stats=stats(gate)
        if identity_stats['p_std']>1e-7 or abs(identity_stats['w_std'])>1e-7 or abs(identity_stats['w_mean']-1)>1e-7:
            raise AssertionError(f'zero gate is not constant identity: {identity_stats}')
        step0_dev_psnr, step0_dev_values = validate(model, dev_rows, ROOT/'datasets/Rain200L', torch.device(args.device))
        baseline_dev_psnr, _ = validate(pristine, dev_rows, ROOT/'datasets/Rain200L', torch.device(args.device))
        if abs(step0_dev_psnr-baseline_dev_psnr)>2e-6:
            raise AssertionError(f'step0 gated/baseline dev mismatch: {step0_dev_psnr} vs {baseline_dev_psnr}')
        # Real reconstruction and auxiliary gradients are measured separately.
        model.train(); optimizer=torch.optim.AdamW(trainable,lr=config['learning_rate'],weight_decay=0.0)
        optimizer.zero_grad(set_to_none=True); output=model(x); recon=F.l1_loss(output,y); aux=F.mse_loss(gate.last_p,target_p(x,y,gate.last_p.shape))
        recon_grads=torch.autograd.grad(recon,trainable,retain_graph=True,allow_unused=True)
        aux_grads=torch.autograd.grad(aux,trainable,retain_graph=True,allow_unused=True)
        recon_norm=float(torch.stack([g.detach().float().norm() for g in recon_grads if g is not None]).norm()) if any(g is not None for g in recon_grads) else 0.0
        aux_norm=float(torch.stack([g.detach().float().norm() for g in aux_grads if g is not None]).norm()) if any(g is not None for g in aux_grads) else 0.0
        (recon+(0.05*aux if mode.startswith('t2_') else 0*aux)).backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable): raise AssertionError('gate gradient missing/nonfinite')
        frozen_max=max(float(p.grad.abs().max()) for p in model.parameters() if not p.requires_grad and p.grad is not None) if any(p.grad is not None for p in model.parameters() if not p.requires_grad) else 0.0
        optimizer.zero_grad(set_to_none=True)
        initial={'identity_maxabs':identity_maxabs,'identity_stats':identity_stats,'reconstruction_gradient_norm':recon_norm,
                 'auxiliary_gradient_norm':aux_norm,'frozen_backbone_gradient_max':frozen_max,
                 'baseline_parameter_hash':baseline_hash,'initialization_parameter_hash':parameter_hash(model)}
        run_dir=args.output/mode;run_dir.mkdir()
        write_json(run_dir/'initial_check.json',initial)
        write_json(run_dir/'dev_step0.json',{'mean_rgb_float_psnr':step0_dev_psnr,'baseline_mean_rgb_float_psnr':baseline_dev_psnr,'per_image':step0_dev_values})
        if recon_norm<=0 or (mode.startswith('t2_') and aux_norm<=0) or frozen_max>0:
            raise AssertionError(f'learnability checks failed {initial}')
        if args.check_only:
            write_json(run_dir/'completion.json', {'status':'component_checks_passed_training_not_run','mode':mode,
                       'steps':0,'identity':initial,'dev_step0_psnr':step0_dev_psnr,
                       'baseline_dev_psnr':baseline_dev_psnr,'backbone_frozen':True,'sealed_test_used':False})
            continue
        # Reset sampler and run exact bounded budget.
        rng=random.Random(SEED); updates=[];start=time.perf_counter(); checkpoint_hash=parameter_hash(model)
        for step in range(1,args.steps+1):
            optimizer.zero_grad(set_to_none=True); recon_values=[]; aux_values=[]
            for _ in range(4):
                x,y=sample_batch(train_rows,ROOT/'datasets/Rain200L',2,128,rng);x,y=x.to(args.device),y.to(args.device)
                output=model(x);recon=F.l1_loss(output,y);aux=F.mse_loss(gate.last_p,target_p(x,y,gate.last_p.shape))
                total=recon+(0.05*aux if mode.startswith('t2_') else 0*aux)
                (total/4).backward();recon_values.append(float(recon.detach()));aux_values.append(float(aux.detach()))
            gate_norm=gradient_norm(trainable);optimizer.step()
            if step==1 or step%50==0 or step==args.steps:
                mean_recon=float(np.mean(recon_values));mean_aux=float(np.mean(aux_values))
                updates.append({'step':step,'reconstruction_loss':mean_recon,'auxiliary_loss':mean_aux,
                                'total_loss':mean_recon+(0.05*mean_aux if mode.startswith('t2_') else 0.),
                                'gate_gradient_norm':gate_norm,**stats(gate),'seconds':time.perf_counter()-start})
        model.eval(); dev_psnr,dev_values=validate(model,dev_rows,ROOT/'datasets/Rain200L',torch.device(args.device))
        final_stats=updates[-1]
        state={'params':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':None,'step':args.steps,
               'python_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if args.device=='cuda' else None,
               'original_initialization_hash':checkpoint_hash,'mode':mode,'config_sha256':sha256(CONFIG_PATH)}
        torch.save(state,run_dir/'latest.pth');write_json(run_dir/'updates.json',updates)
        write_json(run_dir/'completion.json',{'status':'complete','mode':mode,'steps':args.steps,'dev_psnr':dev_psnr,
                   'dev_step0_psnr':step0_dev_psnr,'baseline_dev_psnr':baseline_dev_psnr,
                   'identity':initial,'final_gate':final_stats,'wall_seconds':time.perf_counter()-start,
                   'checkpoint':sha256(run_dir/'latest.pth'),'backbone_frozen':True,'sealed_test_used':False})
        write_json(run_dir/'dev.json',{'mean_rgb_float_psnr':dev_psnr,'per_image':dev_values})
    write_json(args.output/'completion.json',{'status':'complete' if not args.check_only else 'component_checks_passed_training_not_run',
               'variants':2,'steps_each':0 if args.check_only else args.steps,'total_updates':0 if args.check_only else args.steps*2,
               'backbone_frozen':True,'sealed_test_used':False,'formal_m5_or_m6':False})


if __name__=='__main__': main()
