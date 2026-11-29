"""Locked full-image feature extraction and signed RGB correction; no GT prediction interface."""
import csv, hashlib, json, random, subprocess, time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from common import ROOT, build_model, load_checkpoint, pad_input, sha256, write_json
from rpsa_common import load_rows
from rpsa_model import PriorPredictor, prior_maps
from rpsa_v3_common import StructurePredictor, image, sobel, setup
from rpsa_v3_adapter import module_hash

RUN=ROOT/'runs/rgb_correction_v1_20261129'
DOC=Path('/root/autodl-fs/adaptive_transformer/11_RGB校正_v1/E0-E2_20261129/证据快照')
STATE=Path('/root/autodl-fs/adaptive_transformer/Project_State.md')
REV=Path('/root/autodl-fs/adaptive_transformer/revision')
SEEDS=[401,402,403]
QUADS=['RH_SH','RH_SL','RL_SH','RL_SL']
F0=ROOT/'runs/m3_baseline_rain200l_v2_seed100/best.pth'
RAIN=ROOT/'runs/rpsa_v2_20261117/P1_corrected/predictor.pth'
STRUCT=ROOT/'runs/rpsa_v3_20261120/V2/structure_predictor.pth'
REGIONS=ROOT/'runs/rpsa_v4_query_20261124/regions.json'
CONFIG=RAIN.parent/'config.json'
STH=STRUCT.parent/'thresholds.json'

def state(title,body):
    with STATE.open('a') as f:f.write('\n\n## '+datetime.now(timezone.utc).strftime('%Y-%m-%d')+'｜RGB校正v1 '+title+'\n\n'+body+'\n')

def csv_write(path,rows):
    rows=list(rows);path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)

def digest(x):
    if torch.is_tensor(x):x=x.detach().cpu().contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()

def object_hash(x):
    h=hashlib.sha256()
    def visit(v):
        if torch.is_tensor(v):h.update(str((v.dtype,tuple(v.shape))).encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):h.update(str(k).encode());visit(v[k])
        elif isinstance(v,(list,tuple)):
            for z in v:visit(z)
        else:h.update(repr(v).encode())
    visit(x);return h.hexdigest()

def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())

def restore_rng(s):
    random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['cpu']);torch.cuda.set_rng_state_all(s['cuda'])

class CorrectionHead(nn.Module):
    def __init__(self,seed):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.first=nn.Conv2d(110,32,1)
            self.middle1=nn.Conv2d(32,32,3,padding=1,padding_mode='reflect')
            self.middle2=nn.Conv2d(32,32,3,padding=1,padding_mode='reflect')
            self.rgb=nn.Conv2d(32,3,3,padding=1,padding_mode='reflect')
            nn.init.zeros_(self.rgb.weight);nn.init.zeros_(self.rgb.bias)
            with torch.no_grad():self.first.weight[:,108:]=0
    def forward(self,z):
        if z.shape[1]!=110:raise ValueError('110 channels required')
        return self.rgb(F.gelu(self.middle2(F.gelu(self.middle1(F.gelu(self.first(z)))))))

def optimizer(head):return torch.optim.AdamW(head.parameters(),lr=1e-4,betas=(.9,.999),weight_decay=1e-4)

def up(t,padded,hw):return F.interpolate(t,size=padded,mode='bilinear',align_corners=False)[...,:hw[0],:hw[1]]

class FullImageCache:
    """Bounded native-grid CPU FP32 LRU; input-only extraction always precedes GT IO."""
    def __init__(self,rows,max_bytes=38*1024**3):
        self.allowed={r['sample_id']:r for r in rows};self.cache=OrderedDict();self.bytes=0;self.max_bytes=max_bytes;self.meta={};self.hits=0;self.misses=0
        self.model=build_model(seed=None).cuda().eval().requires_grad_(False);load_checkpoint(self.model,F0)
        self.rain=PriorPredictor(96).cuda().eval().requires_grad_(False)
        self.rain.load_state_dict(torch.load(RAIN,map_location='cpu',weights_only=False)['params'])
        self.structure=StructurePredictor().cuda().eval().requires_grad_(False)
        saved=torch.load(STRUCT,map_location='cpu',weights_only=False)
        self.structure.load_state_dict(saved['params'])
        self.captured={};self.handle=self.model.decoder_level2[0].attn.register_forward_pre_hook(lambda m,args:self.captured.update(x=args[0].detach()))
        self.thresholds=json.loads(CONFIG.read_text())['thresholds']
        self.frozen_initial=self.frozen_hashes()
        if (RUN/'cache_metadata.json').exists():self.meta={r['sample_id']:r for r in json.loads((RUN/'cache_metadata.json').read_text())['entries']}
    def frozen_hashes(self):return {k:module_hash(m.state_dict().items()) for k,m in [('F0',self.model),('rain',self.rain),('structure',self.structure)]}
    def get(self,row):
        sid=row['sample_id'];assert sid in self.allowed and row['project_split'] in ('train','dev')
        if sid in self.cache:self.hits+=1;self.cache.move_to_end(sid);return self.cache[sid]
        self.misses+=1
        # No GT path is used in this method.
        with torch.no_grad():
            inp=image(row,'input').cuda();h,w=inp.shape[-2:];xp,pad=pad_input(inp);raw=self.model(xp);x=self.captured['x']
            assert x.shape[1]==96 and x.shape[-2:]==(xp.shape[-2]//2,xp.shape[-1]//2)
            phi=prior_maps(xp,self.thresholds);edge=sobel(xp);r,_=self.rain(x,*phi);s=self.structure(x,edge)
            cues=F.interpolate(torch.cat([*phi,edge],1),size=x.shape[-2:],mode='area')
            proxy_r=F.interpolate((xp-raw.clamp(0,1)).abs().mean(1,True),size=x.shape[-2:],mode='area')
            proxy_s=F.interpolate(sobel(raw.clamp(0,1)),size=x.shape[-2:],mode='area')
            value={k:v[0].detach().cpu().contiguous().numpy().copy() for k,v in dict(I=inp,B=raw[...,:h,:w].clamp(0,1),X=x,cues=cues,r=r,s=s,proxy_r=proxy_r,proxy_s=proxy_s).items()}
            meta={'sample_id':sid,'split':row['project_split'],'input_sha256':row['input']['sha256'],'source_hashes':json.loads((RUN/'sources.json').read_text())['locked'],
                  'H':h,'W':w,'padding':pad,'padded_shape':list(xp.shape[-2:]),'X_shape':list(x.shape),'dtype':'float32',
                  'raw_sha256':digest(raw),'B_sha256':digest(value['B']),'X_sha256':digest(value['X']),
                  'generation_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'input_only_before_GT':True}
        if sid in self.meta:assert self.meta[sid]['X_sha256']==meta['X_sha256'] and self.meta[sid]['B_sha256']==meta['B_sha256'],'cache regeneration changed'
        self.meta[sid]=meta
        size=sum(v.nbytes for v in value.values())
        while self.bytes+size>self.max_bytes and self.cache:
            _,v=self.cache.popitem(last=False);self.bytes-=sum(a.nbytes for a in v.values())
        self.cache[sid]=value;self.bytes+=size
        return value
    def tensor(self,entry,key):return torch.from_numpy(entry[key])[None].cuda()
    def aligned(self,row,calibration=None):
        entry=self.get(row);meta=self.meta[row['sample_id']];hw=(meta['H'],meta['W']);padded=meta['padded_shape']
        x=up(self.tensor(entry,'X'),padded,hw);cues=up(self.tensor(entry,'cues'),padded,hw)
        inp=self.tensor(entry,'I');base=self.tensor(entry,'B')
        if calibration is not None:
            mu=x.new_tensor(calibration['mu_X'])[None,:,None,None];std=x.new_tensor(calibration['sigma_X'])[None,:,None,None];x=(x-mu)/std
        z=torch.cat([x,inp,base,inp-base,cues,torch.zeros((1,2,*hw),device=x.device)],1)
        assert z.shape[1]==110 and not z[:,108:].any()
        return z,base
    def batch(self,descriptors,calibration,targets=True):
        zs=[];bs=[];ys=[];hashes=[]
        for d in descriptors:
            row=self.allowed[d['sample_id']];z,b=self.aligned(row,calibration);y,x=d['y'],d['x']
            zs.append(z[...,y-3:y+131,x-3:x+131]);bs.append(b[...,y:y+128,x:x+128])
            if targets:ys.append(image(row,'gt')[...,y:y+128,x:x+128].cuda())
        zz=torch.cat(zs);bb=torch.cat(bs);yy=torch.cat(ys) if targets else None
        return zz,bb,yy,{'z':digest(zz),'B':digest(bb),'Y':digest(yy) if targets else None,'descriptors':object_hash(descriptors)}
    def flush(self):
        write_json(RUN/'cache_metadata.json',{'mode':'bounded CPU RAM native FP32 LRU; regenerate full input-only F0 on miss','max_bytes':self.max_bytes,'current_bytes':self.bytes,
            'hits':self.hits,'misses':self.misses,'entries':list(self.meta.values()),'persistent_full_feature_cache':False,'sealed_test_pixels_read':0})

def initialize():
    assert not RUN.exists(),'existing run must be examined, never overwrite'
    locked={F0:'46b4ef422a2729af2ecb53fc8770afceff6894702fd457a894562712b7c5e72a',
            ROOT/'manifests/rain200l_v1/pairs.jsonl':'c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214',
            RAIN:'18b0c19e7211af7366ad04ae21c749ffeb518f41584ec6954c0ec4e4cc1069c3',
            STRUCT:'cf94dfd9f09c54850a5377e941507053e7e0c5a53adeb227ad98da62ba0d93c6',
            REGIONS:'615830225b81ae178530a1a48e9b5d9190a16c9b786d3723fa88c18af2583c82'}
    for p,s in locked.items():assert sha256(p)==s,(p,sha256(p))
    _,_,train,dev=load_rows();train=sorted(train,key=lambda r:r['sample_id']);dev=sorted(dev,key=lambda r:r['sample_id'])
    RUN.mkdir();DOC.mkdir(parents=True,exist_ok=True)
    import shutil,sys,platform
    for name,target in [('执行模型清单_RGB校正_v1_E0-E2_20261129.md','scope.md'),('基线误差条件校正_v1_设计与验证路线_20261129.md','design.md')]:shutil.copy2(REV/name,RUN/target)
    shutil.copy2(REGIONS,RUN/'regions.json')
    write_json(RUN/'sources.json',{'locked':{str(p):s for p,s in locked.items()},'additional':{str(p):sha256(p) for p in [CONFIG,STH]},'scope_sha256':sha256(RUN/'scope.md'),'design_sha256':sha256(RUN/'design.md'),
        'prior_history':'P1/V2 pretrained on project train; F0 checkpoint selected using project dev; this dev is repeatedly used and is not independent validation'})
    e1=SEEDS.copy();e2=[(s,a) for s in SEEDS for a in ['P','L']];order=random.Random(20261129);order.shuffle(e1);order.shuffle(e2)
    csv_write(RUN/'run_matrix.csv',[{'phase':'E1','seed':s,'arm':'rgb','order':i+1,'new_updates':1000} for i,s in enumerate(e1)]+[{'phase':'E2','seed':s,'arm':a,'order':i+1,'new_updates':500} for i,(s,a) in enumerate(e2)])
    protocol={'status':'locked_before_data_collection','seeds':SEEDS,'run_order_seed':20261129,'precision':'FP32','TF32':False,'microbatch':8,'effective_batch':8,'core':128,'halo':3,
        'E0_updates_max':50,'formal_updates_max':6000,'optimizer':{'name':'AdamW','lr':1e-4,'betas':[.9,.999],'weight_decay':1e-4,'schedule':'constant','clip':1.0},
        'conditions':{'E1':'L_rgb','E2-P':'L_rgb','E2-L':'L_rgb+0.10 L_per'},'prior_slots':'zero in every formal condition','head_parameters':22915,
        'cache':'bounded 38GiB CPU FP32 native-grid RAM LRU; no lossy persistence; model full recomputation on miss',
        'LPIPS_log_steps':[1,100,500,1000,1100,1500],'bootstrap':{'unit':'30 scenes, six versions first averaged','seed':20261129,'replicates':10000,'two_sided':[.025,.975],'one_sided':[.05,.95]},
        'quality':{'lpips_relative_T0':-.005,'lpips_relative_P':-.0025,'psnr_delta_min':-.05,'ssim_delta_min':-.0005,'mse_relative_max':.01},
        'baseline_tolerances':{'lpips':1e-7,'psnr':1e-5,'ssim':1e-7,'mse':1e-9},'E1_gate':'all three seeds beat both T0 and c_bar with one-sided upper MSE difference <0 and pixel noninferiority',
        'stop':'E0 failure; E1 gate failure; otherwise all six E2 endpoints then return audit','sealed_test_used':False,
        'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()}
    write_json(RUN/'protocol.json',protocol)
    schedules={}
    for seed in SEEDS:
        rng=random.Random(seed);steps=[]
        for step in range(1,1501):
            for item in range(8):
                row=train[rng.randrange(len(train))];h,w=row['input']['height'],row['input']['width'];assert min(h,w)>=134
                steps.append({'step':step,'item':item,'sample_id':row['sample_id'],'y':rng.randint(3,h-131),'x':rng.randint(3,w-131)})
        p=RUN/'sampling'/f'{seed}.csv';csv_write(p,steps);schedules[str(seed)]=sha256(p)
    write_json(RUN/'sampling_hashes.json',schedules)
    write_json(RUN/'environment.json',{'python':sys.version,'executable':sys.executable,'torch':torch.__version__,'numpy':np.__version__,'platform':platform.platform(),'cuda':torch.version.cuda,
        'device':torch.cuda.get_device_name(0),'gpu_total_bytes':torch.cuda.get_device_properties(0).total_memory,'cgroup_memory_limit':Path('/sys/fs/cgroup/memory.max').read_text().strip(),
        'disk_free_bytes':shutil.disk_usage(ROOT).free,'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32})
    for name in ['sources.json','scope.md','design.md','regions.json','run_matrix.csv','protocol.json','sampling_hashes.json','environment.json']:shutil.copy2(RUN/name,DOC/name)
    state('E0 协议锁定','- 五项锁定来源SHA256全部匹配；新目录建立，旧v3/v4与ASTv2源码/证据不修改。\n- 先验槽全部为0；E1三个seed各1000更新，全部通过预定门槛后才执行E2的六个500更新分支。正式上限6000，加独立E0诊断最多6050。\n- 1500步/seed的整图缓存裁剪采样表、独立随机运行顺序、FP32/微批8与scene bootstrap规则已锁定；sealed test像素不读取。')
    return train,dev
