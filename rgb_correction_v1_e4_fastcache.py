"""Avoid unused full-image CPU copies in training. FP32 tensor operations are identical."""
import types
from rgb_correction_v1_e4_core import *

def aligned_tensors(cache,row,condition):
    entry=cache.get(row);meta=cache.meta[row['sample_id']];hw=(meta['H'],meta['W']);padded=meta['padded_shape']
    x=up(cache.base.tensor(entry,'X'),padded,hw);cues=up(cache.base.tensor(entry,'cues'),padded,hw)
    inp=cache.base.tensor(entry,'I');b=cache.base.tensor(entry,'B')
    mu=x.new_tensor(cache.cal['mu_X'])[None,:,None,None];std=x.new_tensor(cache.cal['sigma_X'])[None,:,None,None];x=(x-mu)/std
    shared=torch.cat([x,inp,b,inp-b,cues],1);slots=[]
    for typ,key,mu_key,proxy_key in [(condition[0],'r','mu_r','proxy_r'),(condition[1],'s','mu_s','proxy_s')]:
        if typ=='zero':v=torch.zeros((1,1,*hw),device='cuda')
        elif typ in (f'real_{key}',f'mean_{key}',f'shift_{key}'):
            raw=cache.base.tensor(entry,key);v=up(raw,padded,hw)
            if typ==f'real_{key}':v=v-cache.cal[mu_key]
            elif typ==f'mean_{key}':m=v.double().mean().float();v=m.expand_as(v)-cache.cal[mu_key]
            else:v=torch.roll(v,(hw[0]//2,hw[1]//2),dims=(-2,-1))-cache.cal[mu_key]
        elif typ==f'proxy_{key}':
            rawp=cache.base.tensor(entry,proxy_key);v=up(rawp,padded,hw);scal=cache.cal['scalars'][proxy_key]
            pmean=float(scal['mean']);pstd=float(scal['std']);realstd=float(cache.cal['scalars'][key]['std']);assert pstd>0 and np.isfinite(pstd)
            v=(realstd/pstd)*(v-pmean)+(float(cache.cal['scalars'][key]['mean'])-cache.cal[mu_key])
        else:raise ValueError(typ)
        assert v.shape[-2:]==hw and torch.isfinite(v).all();slots.append(v)
    return torch.cat([shared,*slots],1),b

def fast_batch(self,descriptors,condition,targets=True):
    zs=[];bs=[];ys=[]
    for d in descriptors:
        row=self.allowed[d['sample_id']];z,b=aligned_tensors(self,row,condition);y,x=d['y'],d['x']
        # Clone only the small halo/core, so full images need not stay alive until cat.
        zs.append(z[...,y-3:y+131,x-3:x+131].clone());bs.append(b[...,y:y+128,x:x+128].clone())
        if targets:ys.append(image(row,'gt')[...,y:y+128,x:x+128].cuda())
    zz=torch.cat(zs);bb=torch.cat(bs);yy=torch.cat(ys) if targets else None
    return zz,bb,yy,{'z':digest(zz),'z_first108':digest(zz[:,:108]),'slot108':digest(zz[:,108:109]),'slot109':digest(zz[:,109:110]),'B':digest(bb),'Y':digest(yy) if targets else None,'descriptors':object_hash(descriptors)}

def install(cache):
    if getattr(cache,'fast_batch_validated',False):return
    # Verify on the actual first E4 training batch for all four A routes, no optimization.
    sch=schedule(402);saved=rng_state();records=[]
    for label,route in A_CONDITIONS.items():
        a=cache.batch(sch[1501],route);b=fast_batch(cache,sch[1501],route)
        assert all(torch.equal(x,y) for x,y in zip(a[:3],b[:3]))
        for k in ['z','z_first108','slot108','slot109','B','Y','descriptors']:assert a[3][k]==b[3][k]
        records.append({'condition':label,'FP32_z_B_Y_bitwise_equal':True,'all_required_batch_hashes_equal':True})
    assert object_hash(saved)==object_hash(rng_state())
    out=E4/'engineering_runtime_cache_equivalence.json'
    if not out.exists():write_json(out,{'status':'pass','checks':records,'change':'omit unused whole-image shared/z/I/B CPU copies inside training batch preparation; keep all required actual batch hashes','numeric_forward_changed':False,'parameters_optimizer_changed':False,'optimizer_updates':0,'activation':'after first complete 500-update endpoint','code_sha256':hfile(Path(__file__))})
    cache.batch=types.MethodType(fast_batch,cache);cache.fast_batch_validated=True
