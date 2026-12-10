"""Frozen sampling and the only Stage 14 image reader."""
from collections import Counter
from io import BytesIO
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch

from common import ROOT, sha256

RUN = ROOT/'runs/stage14_d3ast_v1_1/verified_rebuild'
DOC = Path('/root/autodl-fs/adaptive_transformer/14_D3AST_端到端机制验证_20261210/修正版')
MAN = ROOT/'manifests/rain200l_v1/pairs.jsonl'
DATA = ROOT/'datasets/Rain200L'
P1 = ROOT/'runs/rpsa_v2_20261117/P1_corrected/config.json'
CAL = ROOT/'runs/rgb_correction_v1_20261129/calibration.json'
REGIONS = ROOT/'runs/rpsa_v4_query_20261124/regions.json'
MAN_SHA = 'c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214'
STEPS = 30000


def digest_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def durable_line(f, row):
    f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    f.flush()


class Data:
    def __init__(self, log):
        if sha256(MAN) != MAN_SHA:
            raise ValueError('Frozen manifest bytes differ')
        self.log = log
        self.allowed = {}
        self.cache = {}
        self.file_cache = {}
        self.sealed_test_pixels_read = 0
        self.migrations = []
        self.denied = 0
        for line in MAN.read_text().splitlines():
            row = json.loads(line)
            if row['project_split'] in ('train', 'dev'):
                sid = row['sample_id']
                assert sid not in self.allowed
                self.allowed[sid] = row
        self.train, self.dev = [[sid for sid,r in self.allowed.items() if r['project_split']==s] for s in ('train','dev')]
        self.train_scenes, self.dev_scenes = [Counter(self.allowed[s]['scene_id'] for s in split) for split in (self.train,self.dev)]
        assert len(self.train)==1620 and len(self.dev)==180 and len(self.train_scenes)==270 and len(self.dev_scenes)==30
        assert set(self.train_scenes).isdisjoint(self.dev_scenes) and set(self.train_scenes.values())==set(self.dev_scenes.values())=={6}
        unique = {}
        for sid in sorted(self.dev, key=lambda s:int(s.split('/')[-1])):
            unique.setdefault(self.allowed[sid]['scene_id'],sid)
        self.panel = list(unique.values())
        self.block_gt = False

    def get(self, sid, role, purpose):
        allowed = {'train': 'train', 'panel': 'dev', 'evaluate':'dev', 'diagnose':'dev', 'probe':'train', 'preflight':'dev', 'verify':None}
        row = self.allowed.get(sid)
        if row is None or purpose not in allowed or (allowed[purpose] and row['project_split'] != allowed[purpose]) or role not in ('input','gt') or (self.block_gt and role=='gt'):
            self.denied += 1
            durable_line(self.log, dict(sid=sid,role=role,purpose=purpose,access='denied',pixels_read=0))
            raise PermissionError((sid, role, purpose))
        key = sid,role
        if key not in self.cache:
            path = (DATA/row[role+'_path']).resolve()
            if not path.is_relative_to(DATA.resolve()/'train'):
                raise PermissionError('Path escapes the frozen rain training archive')
            meta = row[role]
            if path not in self.file_cache:
                blob = path.read_bytes()
                actual = digest_bytes(blob)
                with Image.open(BytesIO(blob)) as im:
                    if im.mode != 'RGB' or im.size != (meta['width'],meta['height']):
                        raise ValueError(f'{sid}/{role}: unexpected image metadata')
                    array = np.array(im)
                pixel = digest_bytes(str(array.shape).encode()+array.tobytes())
                self.file_cache[path] = actual,pixel,array
            actual,pixel,array = self.file_cache[path]
            if pixel != meta['pixel_sha256']:
                raise ValueError(f'{sid}/{role}: decoded RGB differs from the frozen manifest')
            if actual != meta['sha256']:
                self.migrations.append(dict(sid=sid,role=role,expected=meta['sha256'],actual=actual,pixel_sha256=pixel))
            durable_line(self.log,dict(sid=sid,role=role,purpose=purpose,access='verified_decode',file_sha256=actual,pixel_sha256=pixel,pixels_read=int(array.shape[0]*array.shape[1])))
            self.cache[key] = array
        return self.cache[key]

    def warm(self, splits):
        for sp in splits:
            for sid in getattr(self, sp):
                for role in ('input','gt'):
                    self.get(sid,role,'verify')
        return sum(a.nbytes for _,_,a in self.file_cache.values())

    def sampling(self, seed):
        # Isolated from all model initialization RNGs; retain the predeclared seed100 sample order.
        rng = random.Random(seed)
        tab = np.empty((STEPS,8,5), dtype=np.int32)
        for item in tab.reshape(-1,5):
            ix = rng.randrange(len(self.train))
            meta = self.allowed[self.train[ix]]['input']
            item[:] = ix,rng.randrange(meta['height']-127),rng.randrange(meta['width']-127),rng.randrange(4),rng.randrange(2)
        return tab

    def batch(self, desc, purpose='train', device='cuda'):
        out = [[],[]]
        for ix,y,x,k,flip in desc:
            sid = self.train[ix]
            for group,role in zip(out,('input','gt')):
                a = np.rot90(self.get(sid,role,purpose)[y:y+128,x:x+128],k)
                group.append(a[:,::-1] if flip else a)
        return tuple(torch.from_numpy(np.stack(group)).to(device).permute(0,3,1,2).contiguous().float().div(255) for group in out)

    def whole(self, sid, role, purpose, device='cuda'):
        a = self.get(sid,role,purpose).astype(np.float32)/255
        return torch.from_numpy(a).permute(2,0,1)[None].to(device)


def atomic_torch(path, obj):
    tmp = path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        torch.save(obj,f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def state_hash(state):
    h = hashlib.sha256()
    for name,t in sorted(state.items()):
        h.update(name.encode()+str(t.dtype).encode()+str(tuple(t.shape)).encode()+t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
