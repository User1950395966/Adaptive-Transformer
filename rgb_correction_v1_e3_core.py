"""E3 prior-slot routing and matched-state utilities. All writes target the E3 run."""
import csv,hashlib,json,random,subprocess,sys,time,shutil
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from rgb_correction_v1_core import *
from rgb_correction_v1_evaluate import region_stats,summarize_scenes

E3=ROOT/'runs/rgb_correction_v1_E3_20261129'
E3DOC=Path('/autodl-fs/data/adaptive_transformer/11_RGB校正_v1/E3_先验增量_20261129')
OLD=ROOT/'runs/rgb_correction_v1_20261129'
PROTOCOL=E3DOC/'protocol_spec.json'
SCOPE=E3DOC/'执行模型清单_RGB校正_v1_E3_20261129.md'
PARENT={s:OLD/'training/E2_L'/str(s)/'final.pth' for s in SEEDS}
QUADS=['RH_SH','RH_SL','RL_SH','RL_SL']
A_CONDITIONS={'0':('zero','zero'),'R':('real_r','zero'),'S':('zero','real_s'),'RS':('real_r','real_s')}

def e3state(title,body):
    with STATE.open('a') as f:f.write('\n\n## '+datetime.now(timezone.utc).strftime('%Y-%m-%d')+'｜RGB校正v1 E3 '+title+'\n\n'+body+'\n')

def hfile(p):return sha256(Path(p))
def tensor_hash(x):return digest(x)
def state_hash_obj(x):return object_hash(x)

def load_cal():return json.loads((OLD/'calibration.json').read_text())
def rows():
    _,_,tr,dv=load_rows();return sorted(tr,key=lambda r:r['sample_id']),sorted(dv,key=lambda r:r['sample_id'])

def source_lock():
    spec=json.loads(PROTOCOL.read_text());locked={Path(k):v for k,v in json.loads((OLD/'sources.json').read_text())['locked'].items()}
    inherited=spec.get('existing_sources_sha256_verified',{}) or json.loads((OLD/'sources.json').read_text()).get('locked',{})
    locked.update({Path(k):v for k,v in inherited.items() if k.endswith(('.pth','.json','.csv','.jsonl'))})
    # actual protocol keys may contain /root; all existing files are on same resolved tree.
    checks=[]
    for p,s in locked.items():
        if p.exists():checks.append({'path':str(p),'expected':s,'actual':hfile(p),'pass':hfile(p)==s})
    assert all(z['pass'] for z in checks),[z for z in checks if not z['pass']]
    return checks

def reconstruct_schedule(seed,n=2000):
    tr,_=rows();rng=random.Random(seed);out=[]
    for step in range(1,n+1):
      for item in range(8):
        row=tr[rng.randrange(len(tr))];h,w=row['input']['height'],row['input']['width']
        out.append({'step':step,'item':item,'sample_id':row['sample_id'],'y':rng.randint(3,h-131),'x':rng.randint(3,w-131)})
    return out

def save_schedule():
    out=E3/'sampling';out.mkdir(parents=True,exist_ok=True);reports={}
    for seed in SEEDS:
        full=reconstruct_schedule(seed);csv_write(out/f'{seed}_2000.csv',full)
        old=list(csv.DictReader((OLD/'sampling'/f'{seed}.csv').open()))
        old2=[{k:(int(v) if k in ['step','item','y','x'] else v) for k,v in r.items()} for r in old]
        assert full[:len(old2)]==old2
        reports[str(seed)]={'old_rows':len(old2),'full_rows':len(full),'prefix_match':True,'prefix_sha256':sha256(out/f'{seed}_2000.csv'),'extension_sha256':sha256_bytes(full[len(old2):])}
    write_json(E3/'sampling_verification.json',reports);return reports

def sha256_bytes(x):
    return hashlib.sha256(repr(x).encode()).hexdigest()

class E3Cache:
    def __init__(self,train,dev,cal):
        # Old cache is read-only; it may regenerate only train/dev input features and writes no old metadata.
        self.base=FullImageCache(train+dev);self.cal=cal;self.allowed=self.base.allowed;self.meta=self.base.meta;self.frozen_initial=self.base.frozen_initial
        self.model=self.base.model;self.rain=self.base.rain;self.structure=self.base.structure
    def get(self,row):return self.base.get(row)
    def frozen_hashes(self):return self.base.frozen_hashes()
    def aligned(self,row,condition=('zero','zero')):
        entry=self.get(row);meta=self.meta[row['sample_id']];hw=(meta['H'],meta['W']);padded=meta['padded_shape']
        x=up(self.base.tensor(entry,'X'),padded,hw);cues=up(self.base.tensor(entry,'cues'),padded,hw)
        inp=self.base.tensor(entry,'I');b=self.base.tensor(entry,'B')
        mu=x.new_tensor(self.cal['mu_X'])[None,:,None,None];std=x.new_tensor(self.cal['sigma_X'])[None,:,None,None];x=(x-mu)/std
        shared=torch.cat([x,inp,b,inp-b,cues],1);assert shared.shape[1]==108
        slots=[];slot_names=[]
        for typ,key,mu_key,std_key,proxy_key in [(condition[0],'r','mu_r',None,'proxy_r'),(condition[1],'s','mu_s',None,'proxy_s')]:
            field=typ
            if typ=='zero':v=torch.zeros((1,1,*hw),device='cuda')
            else:
                raw=self.base.tensor(entry,key);v=up(raw,padded,hw)
                if typ=='real':v=v-self.cal[mu_key]
                elif typ=='mean':
                    m=float(v.double().mean().item());v=v.new_full(v.shape,m-self.cal[mu_key])
                elif typ=='shift':
                    v=torch.roll(v,(hw[0]//2,hw[1]//2),dims=(-2,-1))-self.cal[mu_key]
                elif typ=='proxy':
                    # proxy map is stored at native feature grid; align exactly as source cache does.
                    rawp=self.base.tensor(entry,proxy_key);v=up(rawp,padded,hw)
                    scal=self.cal['scalars'][proxy_key.replace('proxy_','') if proxy_key in ('proxy_r','proxy_s') else proxy_key]
                    pmean=float(scal['mean']);pstd=float(scal['std']);realstd=float(self.cal['scalars'][key]['std'])
                    assert pstd>0 and np.isfinite(pstd)
                    v=(realstd/pstd)*(v-pmean)+(float(self.cal['scalars'][key]['mean'])-self.cal[mu_key])
                else:raise ValueError(typ)
            assert v.shape[-2:]==hw and torch.isfinite(v).all();slots.append(v);slot_names.append(typ)
        z=torch.cat([shared,*slots],1);assert z.shape[1]==110
        return z,b,{'shared':tensor_hash(shared),'slot_r':tensor_hash(slots[0]),'slot_s':tensor_hash(slots[1]),'z':tensor_hash(z),'B':tensor_hash(b),'I':tensor_hash(inp),'condition':condition}
    def batch(self,descriptors,condition,targets=True):
        zs=[];bs=[];ys=[];common=[];slots=[];allz=[]
        for d in descriptors:
            row=self.allowed[d['sample_id']];z,b,h=self.aligned(row,condition);y,x=d['y'],d['x']
            zs.append(z[...,y-3:y+131,x-3:x+131]);bs.append(b[...,y:y+128,x:x+128]);common.append(h['shared']);slots.append((h['slot_r'],h['slot_s']));allz.append(h['z'])
            if targets:ys.append(image(row,'gt')[...,y:y+128,x:x+128].cuda())
        zz=torch.cat(zs);bb=torch.cat(bs);yy=torch.cat(ys) if targets else None
        return zz,bb,yy,{'z':tensor_hash(zz),'B':tensor_hash(bb),'Y':tensor_hash(yy) if targets else None,'common_per_image':common,'slot_per_image':slots,'z_per_image':allz,'descriptors':object_hash(descriptors)}
    def flush(self):pass

def init_e3():
    if E3.exists() and (E3/'source_lock.json').exists(): raise RuntimeError('E3 run exists; inspect before resume')
    E3.mkdir(parents=True,exist_ok=True);(E3/'E3_0').mkdir(exist_ok=True);(E3/'E3_A').mkdir(exist_ok=True);(E3/'E3_B').mkdir(exist_ok=True);(E3/'evidence').mkdir(exist_ok=True)
    tr,dv=rows();locked=source_lock();
    for name,target in [(SCOPE,'scope.md'),(PROTOCOL,'protocol_spec.json'),(E3DOC/'README.md','README.md'),(E3DOC/'判定边界示例.json','判定边界示例.json')]:shutil.copy2(name,E3/target)
    write_json(E3/'source_lock.json',{'status':'pass','checks':locked,'old_sources':json.loads((OLD/'sources.json').read_text()),'protocol_sha256':hfile(PROTOCOL),'scope_sha256':hfile(SCOPE),'calibration_sha256':hfile(OLD/'calibration.json'),'parent_sha256':{str(s):hfile(PARENT[s]) for s in SEEDS},'sealed_test_used':False})
    save_schedule()
    protocol=json.loads(PROTOCOL.read_text());write_json(E3/'protocol_runtime.json',{'protocol_sha256':hfile(PROTOCOL),'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'python':sys.version,'TF32':False,'formal_A_updates':0,'formal_B_updates':0,'parents':{str(s):hfile(PARENT[s]) for s in SEEDS},'conditions':A_CONDITIONS})
    e3state('E3-0 协议与来源锁定','- E3清单和protocol_spec.json已复制到新运行目录；来源、校准、三个E2-L parent及采样1500步前缀逐项核验。旧E0–E2目录只读，sealed test像素读取0。\n- A/B潜在运行顺序、2000步采样表和父checkpoint哈希已锁定。')
    return tr,dv
