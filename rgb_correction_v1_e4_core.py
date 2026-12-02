"""E4 continuation utilities. E3 inputs and evidence are read-only."""
import csv,hashlib,json,random,subprocess,sys,time,shutil
from datetime import datetime,timezone
from pathlib import Path
import numpy as np,torch
import torch.nn.functional as F
from rgb_correction_v1_core import *
from rgb_correction_v1_evaluate import region_stats,summarize_scenes

E3=ROOT/'runs/rgb_correction_v1_E3_20261129'
E4=ROOT/'runs/rgb_correction_v1_E4_20261202'
E4DOC=Path('/autodl-fs/data/adaptive_transformer/11_RGB校正_v1/E4_稳定基座与先验复验_20261202')
OLD=ROOT/'runs/rgb_correction_v1_20261129'
PROTOCOL=E4DOC/'protocol_spec.json'
SCOPE=E4DOC/'执行模型清单_RGB校正_v1_E4_稳定基座与先验复验_20261202.md'
PARENT={s:E3/'E3_A'/'0'/str(s)/'final.pth' for s in SEEDS}
QUADS=['RH_SH','RH_SL','RL_SH','RL_SL']
A_CONDITIONS={'0':('zero','zero'),'R':('real_r','zero'),'S':('zero','real_s'),'RS':('real_r','real_s')}

def e4state(title,body):
    with STATE.open('a') as f:f.write('\n\n## '+datetime.now(timezone.utc).strftime('%Y-%m-%d')+'｜RGB校正v1 E4 '+title+'\n\n'+body+'\n')

def hfile(p):return sha256(Path(p))
def tensor_hash(x):return digest(x)
def state_hash_obj(x):return object_hash(x)

def load_cal():return json.loads((OLD/'calibration.json').read_text())
def rows():
    _,_,tr,dv=load_rows();return sorted(tr,key=lambda r:r['sample_id']),sorted(dv,key=lambda r:r['sample_id'])

def source_lock():
    spec=json.loads(PROTOCOL.read_text());src=json.loads((E3/'source_lock.json').read_text())
    locked={Path(k):v for k,v in {**src['old_sources']['locked'],**src['old_sources'].get('additional',{})}.items()}
    locked[Path('/root/autodl-tmp/adaptive_transformer/runs/rgb_correction_v1_20261129/calibration.json')]=spec['frozen_sources']['calibration_sha256']
    for seed,r in spec['parents'].items():locked[Path(r['path'])]=r['sha256']
    for seed in SEEDS:locked[E3/'sampling'/f'{seed}_2000.csv']=sha256(E3/'sampling'/f'{seed}_2000.csv')
    checks=[]
    for p,h in locked.items():
        actual=hfile(p);checks.append({'path':str(p),'expected':h,'actual':actual,'pass':actual==h})
    assert all(z['pass'] for z in checks),[z for z in checks if not z['pass']]
    return checks

def reconstruct_schedule(seed,n=6000):
    tr,_=rows();rng=random.Random(seed);out=[]
    for step in range(1,n+1):
      for item in range(8):
        row=tr[rng.randrange(len(tr))];h,w=row['input']['height'],row['input']['width']
        out.append({'step':step,'item':item,'sample_id':row['sample_id'],'y':rng.randint(3,h-131),'x':rng.randint(3,w-131)})
    return out

def save_schedule():
    out=E4/'sampling';out.mkdir(parents=True,exist_ok=True);reports={}
    for seed in SEEDS:
        full=reconstruct_schedule(seed);csv_write(out/f'{seed}_2000.csv',full)
        old=list(csv.DictReader((E3/'sampling'/f'{seed}_2000.csv').open()))
        old2=[{k:(int(v) if k in ['step','item','y','x'] else v) for k,v in r.items()} for r in old]
        assert full[:len(old2)]==old2
        reports[str(seed)]={'old_rows':len(old2),'full_rows':len(full),'prefix_match':True,'prefix_sha256':sha256_bytes(full[:len(old2)]),'future_sha256':sha256_bytes(full[len(old2):])}
    write_json(E4/'sampling_verification.json',reports);return reports

def sha256_bytes(x):
    return hashlib.sha256(repr(x).encode()).hexdigest()

class E4Cache:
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
        for typ,key,mu_key,proxy_key in [(condition[0],'r','mu_r','proxy_r'),(condition[1],'s','mu_s','proxy_s')]:
            if typ == 'zero':
                v=torch.zeros((1,1,*hw),device='cuda')
            elif typ in (f'real_{key}', f'mean_{key}', f'shift_{key}'):
                raw=self.base.tensor(entry,key);v=up(raw,padded,hw)
                if typ == f'real_{key}':
                    v=v-self.cal[mu_key]
                elif typ == f'mean_{key}':
                    m=v.double().mean().float();v=m.expand_as(v)-self.cal[mu_key]
                else:
                    v=torch.roll(v,(hw[0]//2,hw[1]//2),dims=(-2,-1))-self.cal[mu_key]
            elif typ == f'proxy_{key}':
                rawp=self.base.tensor(entry,proxy_key);v=up(rawp,padded,hw)
                scal=self.cal['scalars'][proxy_key]
                pmean=float(scal['mean']);pstd=float(scal['std']);realstd=float(self.cal['scalars'][key]['std'])
                assert pstd>0 and np.isfinite(pstd)
                v=(realstd/pstd)*(v-pmean)+(float(self.cal['scalars'][key]['mean'])-self.cal[mu_key])
            else:
                raise ValueError(typ)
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
        return zz,bb,yy,{'z':tensor_hash(zz),'z_first108':tensor_hash(zz[:,:108]),'slot108':tensor_hash(zz[:,108:109]),'slot109':tensor_hash(zz[:,109:110]),'B':tensor_hash(bb),'Y':tensor_hash(yy) if targets else None,'common_per_image':common,'slot_per_image':slots,'z_per_image':allz,'descriptors':object_hash(descriptors)}
    def flush(self):
        write_json(E4/'cache_metadata.json',{'entries':list(self.meta.values()),'hits':self.base.hits,'misses':self.base.misses,'bytes':self.base.bytes,'mode':'native FP32 RAM LRU; E3 cache metadata read-only','sealed_test_pixels_read':0})

def init_e4():
    if E4.exists() and (E4/'source_lock.json').exists(): raise RuntimeError('E4 run exists; inspect before resume')
    E4.mkdir(parents=True,exist_ok=True);(E4/'E4_0').mkdir(exist_ok=True);(E4/'E4_A').mkdir(exist_ok=True);(E4/'E4_B').mkdir(exist_ok=True);(E4/'evidence').mkdir(exist_ok=True)
    tr,dv=rows();locked=source_lock();
    for name,target in [(SCOPE,'scope.md'),(PROTOCOL,'protocol_spec.json'),(E4DOC/'README.md','README.md'),(E4DOC/'判定边界示例.json','判定边界示例.json')]:
        if name.exists():shutil.copy2(name,E4/target)
    write_json(E4/'source_lock.json',{'status':'pass','checks':locked,'e3_source_lock':json.loads((E3/'source_lock.json').read_text()),'protocol_sha256':hfile(PROTOCOL),'scope_sha256':hfile(SCOPE),'calibration_sha256':hfile('/root/autodl-tmp/adaptive_transformer/runs/rgb_correction_v1_20261129/calibration.json'),'parent_sha256':{str(s):hfile(PARENT[s]) for s in SEEDS},'sealed_test_used':False})
    save_schedule()
    protocol=json.loads(PROTOCOL.read_text());write_json(E4/'protocol_runtime.json',{'protocol_sha256':hfile(PROTOCOL),'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'device':torch.cuda.get_device_name(0),'torch':torch.__version__,'python':sys.version,'TF32':False,'formal_A_updates':0,'formal_B_updates':0,'parents':{str(s):hfile(PARENT[s]) for s in SEEDS},'conditions':A_CONDITIONS})
    e4state('E4-0协议与来源锁定','- E4清单、机器协议、README、三个E3-A/0 step2000 parent、校准和E3采样前缀已锁定。旧E3证据只读，sealed test像素读取0。\n- E4-A未来6000步采样表和E4-B条件路由待预检后执行。')
    return tr,dv


def schedule(seed):
    groups={}
    for r in csv.DictReader((E4/'sampling'/f'{seed}_2000.csv').open()):
        groups.setdefault(int(r['step']),[]).append({'sample_id':r['sample_id'],'y':int(r['y']),'x':int(r['x'])})
    return groups

def condition_slots(entry,meta,cal,condition):
    # Independent reference route used by preflight and contract tests.
    vals=[]
    for key,typ in zip(['r','s'],condition):
        raw=torch.from_numpy(entry[key])[None].cuda();v=up(raw,meta['padded_shape'],(meta['H'],meta['W']))
        mu=cal['mu_'+key]
        if typ=='zero':a=torch.zeros_like(v)
        elif typ=='real_'+key:a=v-mu
        elif typ=='mean_'+key:a=v.double().mean().to(torch.float32).expand_as(v)-mu
        elif typ=='shift_'+key:a=torch.roll(v,(meta['H']//2,meta['W']//2),(-2,-1))-mu
        elif typ=='proxy_'+key:
            p=up(torch.from_numpy(entry['proxy_'+key])[None].cuda(),meta['padded_shape'],(meta['H'],meta['W']))
            stats=cal['scalars'];a=(stats[key]['std']/stats['proxy_'+key]['std'])*(p-stats['proxy_'+key]['mean'])
        else:raise ValueError(typ)
        vals.append(a)
    return torch.cat(vals,1)

def freeze_orders():
    a=[{'seed':s,'condition':'0','stage':'E4_A','route':['zero','zero']} for s in SEEDS]
    b=[{'seed':s,'condition':c,'stage':'E4_B','route':list(route)} for c,route in A_CONDITIONS.items() for s in SEEDS]
    dest=E4/'run_matrix.json';obj={'A':a,'B':b,'seed':20261202}
    if dest.exists():assert json.loads(dest.read_text())==obj
    else:write_json(dest,obj)
    csv_write(E4/'run_matrix.csv',[{**r,'route':str(r['route']),'order':i+1} for part in [a,b] for i,r in enumerate(part)])
    return a,b

def parent_state(seed,parent_override=None):
    saved=torch.load(parent_override or PARENT[seed],map_location='cpu',weights_only=False)
    head=CorrectionHead(seed).cuda();head.load_state_dict(saved['head'],strict=True)
    opt=optimizer(head);opt.load_state_dict(saved['optimizer'])
    assert object_hash(head.state_dict())==object_hash(saved['head'])
    own=opt.state_dict();assert object_hash(own)==object_hash(saved['optimizer'])
    names=list(head.named_parameters());ids=own['param_groups'][0]['params']
    mapping=[]
    for (name,p),pid in zip(names,ids):
        state=opt.state[p];ref=saved['optimizer']['state'][pid]
        assert int(state['step'])==int(saved['step'])
        assert state['exp_avg'].shape==p.shape and state['exp_avg_sq'].shape==p.shape
        assert object_hash(state)==object_hash(ref)
        mapping.append({'name':name,'state_id':pid,'shape':list(p.shape),'dtype':str(p.dtype),'state_hash':object_hash(state)})
    assert len(mapping)==len(ids) and not head.first.weight[:,108:].any()
    assert not opt.state[head.first.weight]['exp_avg'][:,108:].any() and not opt.state[head.first.weight]['exp_avg_sq'][:,108:].any()
    restore_rng(saved['rng']);opt.zero_grad(set_to_none=True)
    assert object_hash(rng_state())==object_hash(saved['rng'])
    return saved,head,opt,mapping

def pixel_guard(v):
    checks={}
    for m,bound in [('psnr',-.05),('ssim',-.0005),('mse',.01)]:
        z=v[m];point=z['point']>=bound if m!='mse' else z['point']<=bound
        ci=z['q05']>bound if m!='mse' else z['q95']<bound
        checks[m]={'point':z['point'],'q05':z['q05'],'q95':z['q95'],'bound':bound,'point_pass':bool(point),'interval_pass':bool(ci),'pass':bool(point and ci)}
    return {'pass':all(v['pass'] for v in checks.values()),'checks':checks}
