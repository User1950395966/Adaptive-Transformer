"""Pinned AST-v2 loading and the recorded full-image inference path."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM = ROOT / 'repos/ASTv2'
COMMIT = '62f56aacb6fcb3e7f6a8755b693fd5dea6097111'
CONFIG = UPSTREAM / 'Deraining/Options/Deraining_ASTv2_spad.yml'
ARCH = UPSTREAM / 'basicsr/models/archs/ASTv2_arch.py'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def provenance():
    commit = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != COMMIT:
        raise RuntimeError(f'Upstream revision changed: {commit}')
    dirty = subprocess.check_output(['git', '-C', str(UPSTREAM), 'status', '--porcelain'], text=True)
    if dirty:
        raise RuntimeError(f'Upstream tree is modified: {dirty}')
    project = ROOT/'project'
    project_commit = subprocess.check_output(['git','-C',str(project),'rev-parse','HEAD'],text=True).strip()
    local_changes = subprocess.check_output(['git','-C',str(project),'status','--porcelain'],text=True)
    return {'upstream_commit': commit, 'architecture_sha256': sha256(ARCH),
            'config_sha256': sha256(CONFIG), 'network_config_sha256':sha256(CONFIG),
            'torch': torch.__version__, 'numpy':np.__version__, 'python_executable':sys.executable,
            'project_commit':project_commit,'project_dirty':bool(local_changes.strip()),
            'project_source_sha256':{p.name:sha256(p) for p in sorted(project.glob('*.py'))},
            'device': 'cpu'}


def build_model(seed=None):
    provenance()
    if seed is not None:
        torch.manual_seed(seed)
    spec = importlib.util.spec_from_file_location('pinned_astv2_arch', ARCH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cfg = yaml.safe_load(CONFIG.read_text())['network_g'].copy()
    assert cfg.pop('type') == 'ASTv2'
    return module.ASTv2(**cfg).cpu().eval()


def load_checkpoint(model, path, field='params'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or field not in checkpoint:
        raise ValueError(f'Missing checkpoint field {field!r}; available: {list(checkpoint) if isinstance(checkpoint, dict) else type(checkpoint)}')
    state = checkpoint[field]
    own = model.state_dict()
    report = {'path': str(Path(path).resolve()), 'sha256': sha256(path), 'field': field,
              'missing_keys': sorted(set(own) - set(state)),
              'unexpected_keys': sorted(set(state) - set(own)),
              'shape_mismatches': {k: [list(own[k].shape), list(v.shape)] for k, v in state.items()
                                   if k in own and own[k].shape != v.shape}}
    if report['missing_keys'] or report['unexpected_keys'] or report['shape_mismatches']:
        raise ValueError(json.dumps(report, indent=2))
    model.load_state_dict(state, strict=True)
    return report


def read_rgb(path):
    with Image.open(path) as image:
        if image.mode != 'RGB':
            raise ValueError(f'Expected RGB image, got {image.mode}: {path}')
        return np.array(image)


def pad_input(x):
    h, w = x.shape[-2:]
    if min(h, w) < 1:
        raise ValueError('Empty image')
    ph, pw = (-h) % 8, (-w) % 8
    mode = 'reflect' if ph < h and pw < w else 'replicate'
    return F.pad(x, (0, pw, 0, ph), mode=mode), {'height': h, 'width': w, 'pad_bottom': ph, 'pad_right': pw, 'padding_mode': mode}


@torch.inference_mode()
def predict(model, image):
    device = next(model.parameters()).device
    x = torch.from_numpy(image.astype(np.float32) / 255).permute(2, 0, 1).unsqueeze(0).to(device)
    x, padding = pad_input(x)
    y = model(x)[..., :image.shape[0], :image.shape[1]]
    if not torch.isfinite(y).all():
        raise ValueError('Non-finite model output')
    return y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy(), padding


@torch.inference_mode()
def predict_float(model, image):
    """Predict from HWC float RGB in [0,1] without a uint8 round-trip."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or image.dtype.kind != 'f':
        raise ValueError('predict_float expects HWC floating point RGB')
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError('predict_float expects finite RGB values in [0,1]')
    device = next(model.parameters()).device
    x = torch.from_numpy(image.astype(np.float32, copy=False)).permute(2, 0, 1).unsqueeze(0).to(device)
    x, padding = pad_input(x)
    y = model(x)[..., :image.shape[0], :image.shape[1]]
    if not torch.isfinite(y).all():
        raise ValueError('Non-finite model output')
    return y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy(), padding


def to_uint8(image):
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload=json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    # Readers of progress/phase status must never see a partially written JSON.
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent,prefix=path.name+'.',suffix='.tmp',delete=False) as f:
        temporary=Path(f.name)
        try:
            f.write(payload);f.flush();os.fsync(f.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)
