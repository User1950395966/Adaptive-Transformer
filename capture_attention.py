"""Scoped attention instrumentation; original methods always restored."""
from contextlib import contextmanager
from types import MethodType

import torch
import torch.nn.functional as F
from einops import rearrange


def aggregate(b, v, mask=None, gather=False):
    if mask is None:
        return b @ v
    mask = mask.to(device=b.device, dtype=torch.bool)
    if mask.shape != b.shape[:-2] + b.shape[-1:]:
        raise ValueError(f'Mask {mask.shape} must be [batch, head, key] for B {b.shape}')
    if not gather:
        return (b * mask.unsqueeze(-2)) @ v
    counts = mask.sum(-1)
    if not torch.all(counts == counts.flatten()[0]) or counts.min() < 1:
        raise ValueError('Gather requires the same positive k in each head')
    k = int(counts.flatten()[0])
    indices = torch.arange(mask.shape[-1], device=b.device).expand_as(mask)[mask].reshape(*mask.shape[:-1], k)
    bk = torch.gather(b, -1, indices.unsqueeze(-2).expand(*b.shape[:-1], k))
    vk = torch.gather(v, -2, indices.unsqueeze(-1).expand(*v.shape[:-2], k, v.shape[-1]))
    return bk @ vk


def weighted_normalize(q, k, reliability=None, r_min=.05):
    if not 0 < r_min <= 1:
        raise ValueError('r_min must be in (0,1]')
    if reliability is not None:
        r = reliability.to(device=q.device, dtype=q.dtype)
        if r.ndim != 4 or r.shape[1] != 1 or r.shape[0] not in (1, q.shape[0]):
            raise ValueError('Reliability must be Bx1xHxW')
        if r.numel() // r.shape[0] != q.shape[-1] or not torch.isfinite(r).all() or r.min() < 0 or r.max() > 1:
            raise ValueError('Reliability must be aligned, finite and in [0,1]')
        w = (r_min + (1-r_min) * r.flatten(2).unsqueeze(1)).sqrt()
        q, k = q * w, k * w
    return F.normalize(q, dim=-1), F.normalize(k, dim=-1)


@contextmanager
def capture_attention(model, layers, records, masks=None, reliability=None, gather=False):
    """Run only under no_grad/inference_mode; retain selected CPU tensors.

    records=None disables tensor retention for intervention-only forwards.
    masks: dict layer -> boolean [batch,head,key], fixed externally before
    the intervention. reliability: dict layer -> already aligned B1HW.
    This is instrumentation, not a trained reliability model.
    """
    modules = dict(model.named_modules())
    originals = {}
    try:
        for name in layers:
            module = modules[name]
            if module.__class__.__name__ != 'Attention':
                raise ValueError(f'{name} is not Attention')
            originals[name] = module.forward

            def forward(self, x, layer=name):
                if torch.is_grad_enabled():
                    raise RuntimeError('Diagnostic capture must run without autograd')
                batch, channels, height, width = x.shape
                qkv = self.qkv_dwconv(self.qkv(x))
                q, k, v = [rearrange(t, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
                           for t in qkv.chunk(3, dim=1)]
                q, k = weighted_normalize(q, k, None if reliability is None else reliability.get(layer))
                logits = (q @ k.transpose(-2, -1).contiguous()) * self.temperature
                a0 = logits.softmax(dim=-1)
                relu_squared = self.relu(logits) ** 2
                branch = F.gelu(relu_squared) * relu_squared
                modulation = self.att_ca(rearrange(branch, 'b head L c -> b c head L'))
                scale, shift = rearrange(modulation, 'b c head L -> b head L c').chunk(2, dim=-1)
                b = a0 * (1 + scale) + shift
                value_rms = v.square().mean(-1).sqrt()
                if records is not None:
                    records[layer] = {key: value.detach().cpu().clone() for key, value in {
                        'L': logits, 'A0': a0, 'relu_squared': relu_squared, 'branch': branch,
                        'scale': scale, 'shift': shift, 'B': b, 'V': v,
                        'h': a0.mean(-2), 'u': b.abs().mean(-2) * value_rms, 'a': value_rms}.items()}
                out = aggregate(b, v, None if masks is None else masks.get(layer), gather)
                out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=height, w=width)
                return self.project_out(out)

            module.forward = MethodType(forward, module)
        yield
    finally:
        for name, original in originals.items():
            modules[name].forward = original
