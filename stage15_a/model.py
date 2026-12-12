"""Stage 14-v1.1 model. Upstream layers retain their parameter names."""
import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from common import build_model, pad_input


LEVELS = {'decoder_level3': 6, 'decoder_level2': 4, 'decoder_level1': 2, 'refinement': 2}
# cleanliness, channel conditioning, space, key conditioning, fusion conditioning, top-k
MODES = {
    'M_L1': (0, 0, 0, 0, 0, 0), 'M0': (0, 0, 0, 0, 0, 0),
    'M1': (1, 1, 0, 0, 0, 0), 'M2': (0, 0, 1, 0, 0, 16),
    'M3': (1, 1, 1, 1, 1, 16), 'M_aux': (1, 0, 1, 0, 0, 16),
    'M3_keyOnly': (1, 0, 1, 1, 0, 16),
    'M3_noCC': (1, 0, 1, 1, 1, 16), 'M3_noKey': (1, 1, 1, 0, 1, 16),
    'M3_noCond': (1, 1, 1, 1, 0, 16), 'M2_dense': (0, 0, 1, 0, 0, 0),
}


def partition(x, shift):
    b, c, h, w = x.shape
    hp, wp = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    x = F.pad(x, (0, wp-w, 0, hp-h))
    x = torch.roll(x, (-shift, -shift), (-2, -1)) if shift else x
    return x.reshape(b, c, hp//8, 8, wp//8, 8).permute(0, 2, 4, 3, 5, 1).reshape(b, -1, 64, c)


def unpartition(x, h, w, shift):
    b, _, _, c = x.shape
    hp, wp = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    x = x.reshape(b, hp//8, wp//8, 8, 8, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)
    return (torch.roll(x, (shift, shift), (-2, -1)) if shift else x)[..., :h, :w]


def window_geometry(h, w, shift, device):
    hp, wp = (h + 7) // 8 * 8, (w + 7) // 8 * 8
    y, x = torch.meshgrid(torch.arange(hp, device=device), torch.arange(wp, device=device), indexing='ij')
    src_y, src_x = (y + shift) % hp, (x + shift) % wp
    def tokens(z):
        return z.reshape(hp//8, 8, wp//8, 8).permute(0, 2, 1, 3).reshape(-1, 64)
    valid = tokens((src_y < h) & (src_x < w))
    groups = tokens(2 * ((y + shift) >= hp).long() + ((x + shift) >= wp).long())
    legal = valid[:, :, None] & valid[:, None, :] & (groups[:, :, None] == groups[:, None, :])
    return valid, legal


class CleanlinessGate(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.pw1 = nn.Conv2d(c, c//4, 1)
        self.pw2 = nn.Conv2d(c//4, 1, 1)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)

    def forward(self, u):
        return self.pw2(F.gelu(self.pw1(self.dw(u)))).sigmoid()


class Attention(nn.Module):
    def __init__(self, original, mode, shift, seed):
        super().__init__()
        clean, self.cc, self.space, key, self.cond, self.topk = mode
        self.shift = shift
        self.heads = original.num_heads
        for name in ('temperature', 'qkv', 'qkv_dwconv', 'att_ca', 'project_out'):
            setattr(self, name, getattr(original, name))
        c = self.qkv.in_channels
        self.clean = None
        if clean:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 10000)
                self.clean = CleanlinessGate(c)
        self.raw_gamma = None
        if self.space:
            self.cs = cs = c//2
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 20000)
                self.proj_in_s = nn.Conv2d(c, 3*cs, 1, bias=False)
                self.dw_s = nn.Conv2d(3*cs, 3*cs, 3, padding=1, groups=3*cs, bias=False)
                self.proj_out_s = nn.Conv2d(cs, c, 1, bias=False)
                nn.init.zeros_(self.proj_out_s.weight)
                self.rel_bias = nn.Parameter(torch.empty(225, self.heads))
                nn.init.trunc_normal_(self.rel_bias, std=.02)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 30000)
                self.fusion_dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
                self.fuse1 = nn.Conv2d(c+1, c//4, 1)
                self.fuse2 = nn.Conv2d(c//4, c, 1)
                nn.init.zeros_(self.fuse2.weight)
                nn.init.zeros_(self.fuse2.bias)
            self.log_tau = nn.Parameter(torch.full((self.heads,), math.log(10)))
            if key:
                self.raw_gamma = nn.Parameter(torch.full((self.heads,), math.log(math.expm1(2))))
            p = torch.arange(64)
            relative = ((p[:, None]//8-p[None, :]//8+7)*15 + p[:, None]%8-p[None, :]%8+7)
            self.register_buffer('relative', relative, persistent=False)
        self.last_w = None
        self.audit = None
        self.intervention = None
        self.summary = None

    def channel(self, u, w=None):
        b, c, h, width = u.shape
        q, k, v = (z.reshape(b, self.heads, c//self.heads, h*width) for z in self.qkv_dwconv(self.qkv(u)).chunk(3, 1))
        if w is not None:
            m = (.10 + .90*w).sqrt().reshape(b, 1, 1, h*width)
            q, k = q*m, k*m
        score = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-1, -2).contiguous()) * self.temperature
        a1 = score.relu().square()
        scale, shift = self.att_ca((F.gelu(a1)*a1).permute(0, 3, 1, 2)).permute(0, 2, 3, 1).chunk(2, -1)
        return self.project_out(((score.softmax(-1)*(1+scale)+shift) @ v).reshape(b, c, h, width))

    def spatial(self, u, w):
        b, _, h, width = u.shape
        shift = self.shift
        valid, legal = window_geometry(h, width, shift, u.device)
        q, k, v = (partition(z, shift).reshape(b, -1, 64, self.heads, self.cs//self.heads).transpose(2, 3).contiguous()
                   for z in self.dw_s(self.proj_in_s(u)).chunk(3, 1))
        score = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-1,-2))
        score = score * self.log_tau.clamp(max=math.log(100)).exp()[None, None, :, None, None]
        score = score + self.rel_bias[self.relative].permute(2, 0, 1)[None, None]
        if self.raw_gamma is not None and self.intervention != 'no_key':
            wk = partition(w, shift)[..., 0]
            score = score - F.softplus(self.raw_gamma)[None, None, :, None, None] * (1-wk[:, :, None, None, :])
        # Only invalid query rows get a safe placeholder. It is removed after softmax.
        safe = legal | ((~valid)[:, :, None] & (torch.arange(64, device=u.device) == 0))
        score = score.masked_fill(~safe[None, :, None], -torch.inf)
        if self.topk:
            top, indices = score.topk(self.topk, dim=-1)
            selected = top.softmax(-1)
            weights = torch.zeros_like(score).scatter(-1, indices, selected)
        else:
            weights = score.softmax(-1)
        weights = weights.masked_fill(~valid[None, :, None, :, None], 0)
        if self.audit is not None:
            self.audit(valid, legal, weights)
        out = (weights @ v).transpose(2, 3).reshape(b, -1, 64, self.cs)
        return self.proj_out_s(unpartition(out, h, width, shift))

    def forward(self, u):
        w = self.clean(u) if self.clean is not None else None
        self.last_w = w
        if w is not None and self.intervention == 'mean':
            w = w.mean((-2, -1), keepdim=True).expand_as(w)
        if w is not None and self.intervention == 'shuffle':
            w = torch.roll(w, (max(1,w.shape[-2]//2), max(1,w.shape[-1]//2)), (-2,-1))
        out_c = self.channel(u, w if self.cc and self.intervention != 'no_cc' else None)
        if not self.space:
            return out_c
        out_s = self.spatial(u, w)
        cond = 1-w if self.cond and self.intervention != 'no_cond' else torch.zeros_like(u[:, :1])
        g = self.fuse2(F.gelu(self.fuse1(torch.cat((self.fusion_dw(u), cond), 1)))).sigmoid()
        if self.summary is not None:
            self.summary(out_c, out_s, g)
        return out_c + g*out_s


class Model(nn.Module):
    def __init__(self, kind, seed, base=None):
        super().__init__()
        self.kind = kind
        self.base = copy.deepcopy(base) if base is not None else build_model(seed)
        self.layers = {}
        mode = MODES[kind]
        if any(mode):
            for level, count in LEVELS.items():
                stage = getattr(self.base, level)
                assert len(stage) == count
                for i, block in enumerate(stage):
                    name = f'{level}.{i}.attn'
                    block.attn = Attention(block.attn, mode, 4*(i%2), 1000*seed + len(self.layers))
                    self.layers[name] = block.attn

    def core(self, padded):
        return self.base(padded)

    def forward(self, inp_img, return_aux=False):
        x, metadata = pad_input(inp_img) if any(s % 8 for s in inp_img.shape[-2:]) else (inp_img, {"pad_right": 0, "pad_bottom": 0, "padding_mode": "reflect"})
        h, w = inp_img.shape[-2:]
        try:
            y = self.core(x)[..., :h, :w]
            if return_aux:
                return y, {'clean': {n:a.last_w for n,a in self.layers.items() if a.last_w is not None}, 'padding': metadata}
            return y
        finally:
            for a in self.layers.values():
                a.last_w = None
