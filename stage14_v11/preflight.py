"""Verify the frozen architecture and actual runtime before any formal updates."""
import gc
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from common import ROOT, UPSTREAM, COMMIT, ARCH, CONFIG, build_model, pad_input, predict, sha256, write_json
from .data import RUN, DOC, MAN, P1, CAL, REGIONS, Data, atomic_torch, digest_bytes, state_hash
from .model import Model, Attention, MODES, partition, unpartition, window_geometry
from .train import setup, metric_net, losses, optimizer, update, train, capture_rng, restore_rng, read_checkpoint

MAIN = ('M_L1','M0','M1','M2','M3')


def provenance():
    import importlib.metadata as md
    import lpips
    assert subprocess.check_output(['git','-C',str(UPSTREAM),'rev-parse','HEAD'],text=True).strip()==COMMIT
    assert not subprocess.check_output(['git','-C',str(UPSTREAM),'status','--porcelain']).strip()
    lp = Path(lpips.__file__).parent/'weights/v0.1/alex.pth'
    alex = Path(torch.hub.get_dir())/'checkpoints/alexnet-owt-7be5be79.pth'
    assert sha256(alex)=='7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02'
    assert sha256(lp)=='df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0'
    assert json.loads(P1.read_text())['targets']['tau_r']==0.12941177189350128
    cal = json.loads(CAL.read_text())
    assert cal['status']=='frozen_train_only' and cal['M0']>0 and cal['P0']>0
    paths = [ARCH,CONFIG,MAN,P1,CAL,REGIONS,lp,alex,*(Path(__file__).parent.glob('*.py')),ROOT/'project/common.py',ROOT/'project/metrics.py']
    sources = {str(p):sha256(p) for p in paths}
    env = dict(python=sys.executable,python_version=sys.version, torch=torch.__version__,cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(),deterministic=torch.are_deterministic_algorithms_enabled(),
               cpu_threads=torch.get_num_threads(),cuda_available=torch.cuda.is_available(),tf32=False,
               packages={p:md.version(p) for p in ('torchvision','lpips','numpy','scipy','Pillow','einops')},
               disk_free_bytes={str(p):shutil.disk_usage(p).free for p in (RUN,DOC)},upstream_commit=COMMIT)
    if env['cuda_available']:
        env['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
    write_json(RUN/'environment.json',env)
    write_json(RUN/'source_manifest.json',sources)
    return env,sources


def geometry_checks(device, base):
    gate = Attention(base.decoder_level3[0].attn,MODES['M3'],0,100).to(device)
    gate.proj_out_s.weight.data.normal_(std=.02)
    checks = []
    for h,w,shift in [(8,8,0),(8,8,4),(17,19,0),(17,19,4),(3,5,4),(8,16,4)]:
        xp = torch.arange(1,h*w+1,device=device).reshape(1,1,h,w)
        t = partition(xp,shift)[0,...,0]
        valid, legal = window_geometry(h,w,shift,device)
        assert torch.equal(unpartition(t[None,:,:,None],h,w,shift),xp)
        ts=t.cpu().numpy()
        # Independent unrolled-grid reference: compare coordinates in the same non-cyclic shifted window.
        ref = np.zeros(tuple(legal.shape),dtype=bool)
        for wi, ids in enumerate(ts):
            for qi,q in enumerate(ids):
                if q:
                    y,x=divmod(int(q)-1,w)
                    for ki,k in enumerate(ids):
                        if k:
                            yy,xx=divmod(int(k)-1,w)
                            ref[wi,qi,ki]=((y-shift)//8,(x-shift)//8)==((yy-shift)//8,(xx-shift)//8)
        assert torch.equal(legal.cpu(),torch.from_numpy(ref))
        assert int(valid.sum())==h*w and torch.equal(legal.diagonal(dim1=-1,dim2=-2),valid)
        u=torch.randn(2,gate.qkv.in_channels,h,w,device=device,requires_grad=True)
        gate.shift=shift
        for topk in (16,0):
            gate.topk=topk
            def audit(v,l,a):
                active=a>0
                assert not (active & ~l[None,:,None]).any()
                counts=active.sum(-1)
                expected=l.sum(-1).clamp(max=topk) if topk else l.sum(-1)
                assert (counts==expected[None,:,None]).all()
                checks.append(dict(h=h,w=w,shift=shift,topk=topk,illegal=0,min_candidates=int(l.sum(-1)[v].min()),max_candidates=int(l.sum(-1).max())))
            gate.audit=audit
            z=gate.spatial(u,torch.rand_like(u[:,:1]))
            grads=torch.autograd.grad(z.square().mean(),(u,gate.proj_in_s.weight,gate.raw_gamma))
            assert torch.isfinite(z).all() and all(torch.isfinite(g).all() for g in grads)
    return checks


def tests(device, data):
    torch.manual_seed(20261210)
    base = build_model(100)
    base_sd = base.state_dict()
    synthetic = torch.rand(2,3,128,128,device=device)
    base_output=None
    result={}
    extra={}
    for kind in MODES:
        m = Model(kind,100,base)
        ms = m.base.state_dict()
        assert all(torch.equal(ms[k],v) for k,v in base_sd.items())
        for name,v in ms.items():
            if name not in base_sd:
                h=state_hash({name:v})
                assert h==extra.setdefault(name,h)
        info = dict(parameters=sum(p.numel() for p in m.parameters()),shared_tensor_count=len(base_sd),initial_sha256=state_hash(m.state_dict()))
        m.to(device).eval()
        with torch.no_grad():
            y=m(synthetic)
            if base_output is None:
                base_output=y
            info['initial_max_abs']=float((y-base_output).abs().max())
            assert info['initial_max_abs']<1e-6
            assert torch.equal(y,m(synthetic))
            if kind in MAIN:
                for h,w in ((128,128),(321,481),(481,321),(3,5)):
                    o=m(torch.rand(1,3,h,w,device=device))
                    assert o.shape[-2:]==(h,w) and torch.isfinite(o).all()
            if kind=='M0':
                row=data.get(data.panel[0],'input','preflight')
                ref=predict(m.base,row)[0]
                p=m(data.whole(data.panel[0],'input','preflight',device)).clamp(0,1)
                info['project_entry_max_abs']=float(np.abs(ref-p[0].permute(1,2,0).cpu().numpy()).max())
                assert info['project_entry_max_abs']<1e-6, info['project_entry_max_abs']
            if kind=='M3':
                data.block_gt=True
                try:
                    x=data.whole(data.panel[0],'input','preflight',device)
                    for mode in (True,False):
                        m.train(mode)
                        for aux in (True,False):
                            y=m(x,return_aux=aux)
                            if aux:
                                assert len(y[1]['clean'])==14
                    assert list(inspect.signature(m.forward).parameters)==['inp_img','return_aux']
                finally:
                    data.block_gt=False
        result[kind]=info
        del m, y
        if device=='cuda': torch.cuda.empty_cache()
    g=geometry_checks(device,base)
    a=base.decoder_level3[0].attn.to(device)
    cc=Attention(a,MODES['M1'],0,100).to(device)
    u=torch.randn(1,a.qkv.in_channels,13,15,device=device)
    with torch.no_grad():
        cc_err=[]
        for factor in (1.,0.,1e-24,1e-4):
            x=u*factor
            ref=a(x)
            z=cc.channel(x,torch.full_like(x[:,:1],.5))
            assert torch.isfinite(z).all()
            cc_err.append(float((z-ref).abs().max()))
        assert cc_err[0]<1e-6
    return dict(models=result,window_masks=g,cc_error_normal_zero_nearzero_small=cc_err,gt_free_forward=True)


def grad_resume(data,net,tab):
    m = Model('M3',100).cuda().train()
    opt, sch = optimizer(m)
    b0,b1=[data.batch(tab[i,:1],'probe') for i in (0,1)]
    terms,_=losses(m,net,*b0)
    shared=m.base.patch_embed.proj.weight
    norm = {k:float(torch.autograd.grad(v,shared,retain_graph=True)[0].norm()) for k,v in terms.items()}
    assert norm['lpips']>0 and norm['clean']==0, norm
    del terms
    s1=update(m,net,opt,sch,b0,1,True)
    a=m.base.decoder_level3[0].attn
    assert a.proj_out_s.weight.grad.norm()>0 and a.proj_in_s.weight.grad.norm()==0
    counts_active = sum(p.numel() for p in m.parameters() if p.grad is not None)
    after,_=losses(m,net,*b1)
    clean_after=float(torch.autograd.grad(after['clean'],shared)[0].norm())
    assert clean_after>0
    del after
    tmp=RUN/'probe_resume.pth'
    atomic_torch(tmp,dict(model=m.state_dict(),optimizer=opt.state_dict(),scheduler=sch.state_dict(),rng=capture_rng(),step=1,next_descriptor_sha256=digest_bytes(tab[1,:1].tobytes())))
    s2=update(m,net,opt,sch,b1,1,True)
    assert a.proj_in_s.weight.grad.norm()>0 and a.fuse2.weight.grad.norm()>0 and a.clean.dw.weight.grad.norm()>0
    state=state_hash(m.state_dict())
    ref_opt = {str(key)+'.'+k:v for key,d in opt.state_dict()['state'].items() for k,v in d.items() if torch.is_tensor(v)}
    ref_hash=state_hash(ref_opt)
    reset=read_checkpoint(tmp)
    m.load_state_dict(reset['model']);opt.load_state_dict(reset['optimizer']);sch.load_state_dict(reset['scheduler']);restore_rng(reset['rng'])
    assert reset['step']==sch.last_epoch==1 and reset['next_descriptor_sha256']==digest_bytes(tab[1,:1].tobytes())
    s3=update(m,net,opt,sch,b1,1,True)
    actual_opt={str(key)+'.'+k:v for key,d in opt.state_dict()['state'].items() for k,v in d.items() if torch.is_tensor(v)}
    assert s2==s3 and state==state_hash(m.state_dict()) and ref_hash==state_hash(actual_opt)
    return dict(shared_grad_norm=norm,clean_shared_grad_after_step1=clean_after,step1=s1,step2=s2,parameters_with_gradient=counts_active,resume_exact=True)


def cost(model, dev):
    model.eval()
    shapes=(128,128),(321,481),(481,321)
    out={}
    with torch.inference_mode():
        for h,w in shapes:
            x=torch.rand(1,3,h,w,device=dev)
            for _ in range(10): model(x)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            times=[]
            for _ in range(30):
                t=time.perf_counter(); model(x); torch.cuda.synchronize(); times.append(time.perf_counter()-t)
            out[f'{h}x{w}']=dict(median_sec=float(np.median(times)),p95_sec=float(np.quantile(times,.95)),peak_allocated_bytes=torch.cuda.max_memory_allocated())
    return out


def macs(m, device):
    from collections import Counter
    count=Counter()
    hooks=[]
    def conv(mod, args, y):
        count['convolution']+=y.numel()*mod.weight[0].numel()
    def att(mod,args,y):
        b,c,h,w=args[0].shape
        heads = mod.heads if isinstance(mod,Attention) else mod.num_heads
        count['channel_matmul'] += 2*b*heads*(c//heads)**2*h*w
        if isinstance(mod,Attention) and mod.space:
            count['spatial_dense_matmul'] += 2*b*((h+7)//8)*((w+7)//8)*64**2*mod.cs
    for mod in m.modules():
        if isinstance(mod,torch.nn.Conv2d): hooks.append(mod.register_forward_hook(conv))
        if isinstance(mod,Attention) or type(mod).__name__=='Attention': hooks.append(mod.register_forward_hook(att))
    with torch.inference_mode(): m(torch.rand(1,3,128,128,device=device))
    for hook in hooks: hook.remove()
    return dict(macs=sum(count.values()),flops_mul_add_only=2*sum(count.values()),terms=dict(count),unaccounted=['padding','normalization','activations','softmax','topk','mask','scatter','elementwise','shuffle'])


def main():
    setup()
    RUN.mkdir(parents=True,exist_ok=True); DOC.mkdir(parents=True,exist_ok=True)
    env,sources=provenance()
    dest = RUN/'stage14_0_preflight.json'
    result=dict(status='engineering_in_progress',formal_updates=0)
    try:
        with (RUN/'preflight_reads.jsonl').open('a') as f:
            data=Data(f)
            dev='cuda' if env['cuda_available'] else 'cpu'
            result['checks']=tests(dev,data)
            write_json(dest,result)
            if dev=='cpu':
                result['status']='awaiting_gpu'
                return
            (RUN/'sampling').mkdir(exist_ok=True)
            for seed in (100,101,102):
                tab=data.sampling(seed)
                path=RUN/'sampling'/f'{seed}.npz'
                if path.exists():
                    with np.load(path) as z: assert np.array_equal(tab,z['table']) and np.array_equal(data.train,z['sample_ids'])
                else:
                    np.savez_compressed(path,table=tab,sample_ids=np.array(data.train),fields=np.array(['sample_id_index','y','x','rot90_k','hflip']))
            tab=data.sampling(100)
            start=time.perf_counter()
            result['dataset']=dict(decoded_ram_bytes=data.warm(('train','dev')),warm_sec=time.perf_counter()-start,migration_file_hash_differences=data.migrations)
            result['sample_pixel_hashes']={str(i):[digest_bytes(t.numpy().tobytes()) for t in data.batch(tab[i],device='cpu')] for i in (0,999,29999)}
            result['sealed_test_pixels_read']=data.sealed_test_pixels_read
            net=metric_net(dev)
            result['resume']=grad_resume(data,net,tab)
            write_json(dest,result)
            rejected=[]
            probe_binding=dict(source_sha256=digest_bytes(json.dumps(sources,sort_keys=True).encode()),configuration='engineering_only')
            for micro in (8,4,2,1):
                try:
                    m=Model('M3',100).cuda().train()
                    opt,sch=optimizer(m)
                    torch.cuda.reset_peak_memory_stats()
                    update(m,net,opt,sch,data.batch(tab[0],'probe'),micro)
                    peak=max(torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved())
                    if peak<=20*2**30: break
                    rejected.append(dict(micro=micro,peak_bytes=peak))
                except torch.cuda.OutOfMemoryError:
                    rejected.append(dict(micro=micro,reason='OOM'))
                finally:
                    del m,opt,sch
                    gc.collect(); torch.cuda.empty_cache()
            else:
                raise RuntimeError('No allowed micro-batch satisfies the 20 GiB cap')
            result['micro']=micro
            result['rejected_micro_batches']=rejected
            result['probe']={k:train(RUN/'probes'/f'{k}_{int(time.time())}',k,100,data,net,tab,micro,probe_binding,limit=30,probe=True) for k in ('M0','M3')}
            assert all(x['status']=='probe_complete' and x['peak_reserved_bytes']<=20*2**30 for x in result['probe'].values())
            result['efficiency']={}
            for k in MAIN:
                m=Model(k,100).cuda().eval()
                result['efficiency'][k]=dict(cost=cost(m,dev),complexity=macs(m,dev),aggregation='dense masked matmul' if MODES[k][2] else None)
                del m; torch.cuda.empty_cache()
            mx=max(p['checkpoint_bytes'] for p in result['probe'].values())
            space=16*(4*mx+40*2**20)+mx+5*2**30
            assert shutil.disk_usage(RUN).free>=space
            result['disk_plan_bytes_including_reserve']=space
            result['seconds_per_trajectory']={k:30000*p['median_step_sec']+30*p['panel_sec']+60*p['save_sec']/2 for k,p in result['probe'].items()}
            assert not subprocess.check_output(['git','-C',str(UPSTREAM),'status','--porcelain']).strip()
            result['status']='pass'
    except BaseException as e:
        result['status']='engineering_failure'
        result['error']=repr(e)
        raise
    finally:
        write_json(dest,result)
        shutil.copy2(dest,DOC/dest.name)


if __name__=='__main__':
    main()
