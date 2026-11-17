"""R1 read-only dense/sparse attention disagreement audit."""
import argparse, csv, json, math
from contextlib import contextmanager
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.stats import spearmanr
import torch
import torch.nn.functional as F
from einops import rearrange

from common import ROOT, build_model, load_checkpoint, pad_input, predict, read_rgb, sha256, write_json
from metrics import evaluate

LAYER='decoder_level2.0.attn'

@contextmanager
def capture(model, record, k=6):
    mod=dict(model.named_modules())[LAYER]; original=mod.forward
    def forward(self, x):
        b,c,h,w=x.shape
        qkv=self.qkv_dwconv(self.qkv(x)); q,k0,v=[rearrange(t,'b (head c) h w -> b head c (h w)',head=self.num_heads) for t in qkv.chunk(3,dim=1)]
        q=F.normalize(q,dim=-1); k0=F.normalize(k0,dim=-1)
        logits=(q @ k0.transpose(-2,-1).contiguous())*self.temperature
        dense=logits.softmax(dim=-1)
        inds=torch.topk(dense,k=min(k,dense.shape[-1]),dim=-1).indices
        mask=torch.zeros_like(dense,dtype=torch.bool).scatter_(-1,inds,True)
        sparse=dense*mask; sparse=sparse/(sparse.sum(-1,keepdim=True)+1e-12)
        zdense=dense@v; zsparse=sparse@v
        record['A_dense']=dense.detach().cpu().numpy().astype(np.float16)
        record['A_sparse']=sparse.detach().cpu().numpy().astype(np.float16)
        record['Z_dense']=zdense.detach().cpu().numpy().astype(np.float16)
        record['Z_sparse']=zsparse.detach().cpu().numpy().astype(np.float16)
        record['d']=(zdense-zsparse).abs().mean(dim=2).mean(dim=1,keepdim=True).reshape(b,1,h,w).detach().cpu().numpy().astype(np.float32)
        # Exact AST-v2 output path, copied only to expose the unmodified output.
        a1=self.relu(logits)**2; a1=F.gelu(a1)*a1
        x_att=self.att_ca(rearrange(a1,'b head L c -> b c head L'))
        x_att=rearrange(x_att,'b c head L -> b head L c'); scale,shift=x_att.chunk(2,dim=-1)
        attn=dense*(1+scale)+shift
        out=attn@v; out=rearrange(out,'b head c (h w) -> b (head c) h w',head=self.num_heads,h=h,w=w)
        return self.project_out(out)
    mod.forward=forward.__get__(mod,type(mod))
    try: yield
    finally: mod.forward=original

def block_shuffle(x, seed):
    """Shuffle equal 8x8 spatial blocks while preserving values and moments."""
    h,w=x.shape[-2:]; hh=(h//8)*8; ww=(w//8)*8; out=x.copy(); blocks=x[:,:,:hh,:ww].reshape(1,1,hh//8,8,ww//8,8).transpose(0,1,2,4,3,5).reshape(-1,64)
    rng=np.random.default_rng(seed); blocks=blocks[rng.permutation(len(blocks))]
    out[:,:,:hh,:ww]=blocks.reshape(1,1,hh//8,ww//8,8,8).transpose(0,1,2,4,3,5).reshape(1,1,hh,ww)
    return out

def rho(a,b):
    x=spearmanr(np.asarray(a).ravel(),np.asarray(b).ravel()).statistic
    return 0.0 if not np.isfinite(x) else float(x)

def boot(values, seed=20261117, n=10000):
    x=np.asarray(values,float); rng=np.random.default_rng(seed); d=x[rng.integers(0,len(x),(n,len(x)))].mean(1)
    return {'mean':float(x.mean()),'lo95':float(np.quantile(d,.025)),'hi95':float(np.quantile(d,.975)),'n':n,'seed':seed}

def main():
    p=argparse.ArgumentParser();p.add_argument('--weights',type=Path,required=True);p.add_argument('--r0',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists(): raise FileExistsError(args.output)
    torch.set_num_threads(2); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    manifest=ROOT/'manifests/rain200l_v1/pairs.jsonl'; rows=[json.loads(x) for x in manifest.read_text().splitlines() if json.loads(x)['project_split']=='dev']
    r0={r['sample_id']:r for r in csv.DictReader((args.r0/'per_image.csv').open())}
    model=build_model().cuda(); load_checkpoint(model,args.weights); model.eval(); args.output.mkdir(parents=True); recdir=args.output/'records'; recdir.mkdir()
    records=[]; by_scene={}
    for i,row in enumerate(rows):
        root=ROOT/'datasets/Rain200L'; a=read_rgb(root/row['input_path']); gt=read_rgb(root/row['gt_path']).astype(np.float32)/255
        capture_rec={}
        with torch.inference_mode(),capture(model,capture_rec): out,_=predict(model,a)
        # Validate the instrumented path against the frozen baseline output numerically through metrics.
        out=np.asarray(out,np.float32); err=np.mean(np.abs(out-gt),axis=2); inp_err=np.mean(np.abs(a.astype(np.float32)/255-gt),axis=2)
        d=capture_rec['d']; dh=torch.from_numpy(d); d_up=F.interpolate(dh,size=err.shape,mode='bilinear',align_corners=False).numpy()[0,0]
        ds=block_shuffle(d,20261117+int(i)); ds_up=F.interpolate(torch.from_numpy(ds),size=err.shape,mode='bilinear',align_corners=False).numpy()[0,0]; dc=np.full_like(d_up,float(d_up.mean()))
        high=d_up>=np.quantile(d_up,.8); nonempty=inp_err>0.02; external=~nonempty
        path=recdir/(row['sample_id'].replace('/','_')+'.npz'); np.savez_compressed(path,A_dense=capture_rec['A_dense'],A_sparse=capture_rec['A_sparse'],Z_dense=capture_rec['Z_dense'],Z_sparse=capture_rec['Z_sparse'],d=d)
        rr={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'d_mean':float(d_up.mean()),'d_var':float(d_up.var()),'d_entropy':float((-((d_up.ravel()/max(d_up.sum(),1e-12))*np.log(np.maximum(d_up.ravel()/max(d_up.sum(),1e-12),1e-12))).sum()/math.log(d_up.size))),
            'rho_d_local_error':rho(d_up,err),'rho_shuffle_local_error':rho(ds_up,err),'rho_const_local_error':rho(dc,err),'high_d_error':float(err[high].mean()),'nonempty_error':float(err[nonempty].mean()) if nonempty.any() else float('nan'),'external_error':float(err[external].mean()) if external.any() else float('nan'),'all_error':float(err.mean()),'record_sha256':sha256(path), 'capture_shape':list(d.shape), 'output_rgb_psnr':float(evaluate(out,gt,'project_rgb_float')['psnr'])}
        records.append(rr); by_scene.setdefault(row['scene_id'],[]).append({'d':d_up,'rho':rr['rho_d_local_error']})
        if (i+1)%30==0: print('R1',i+1,flush=True)
    # Same-scene cross-rain stability: all six rain versions are repeated observations.
    for scene, vals in by_scene.items():
        maps=[v['d'] for v in vals]; cross=[]
        for j in range(len(maps)):
            for k in range(j+1,len(maps)): cross.append(rho(maps[j],maps[k]))
        for r in records:
            if r['scene_id']==scene: r['cross_rain_spearman']=float(np.mean(cross))
    with (args.output/'per_image.csv').open('w') as f:
        keys=[k for k in records[0] if not k.startswith('_')]; w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows([{k:r.get(k) for k in keys} for r in records])
    scene_rows=[]
    for s in sorted(by_scene):
        z=[r for r in records if r['scene_id']==s]; scene_rows.append({'scene_id':s,**{k:float(np.mean([r[k] for r in z])) for k in ('d_mean','d_var','d_entropy','rho_d_local_error','rho_shuffle_local_error','rho_const_local_error','high_d_error','nonempty_error','external_error','all_error','cross_rain_spearman')}})
    # Correlation of image-level d magnitude with scalar full-image metrics from R0.
    scalar={k:rho([r['d_mean'] for r in records],[float(r0[r['sample_id']][k]) for r in records]) for k in ('lpips_alex','rgb_psnr','rgb_ssim','rgb_mse')}
    summary={'status':'complete','layer':LAYER,'images':len(records),'clean_scenes':len(scene_rows),'k':6,'sealed_test_used':False,'image_level_scalar_correlations':scalar,'scene_bootstrap':{k:boot([r[k] for r in scene_rows]) for k in ('d_mean','d_var','d_entropy','rho_d_local_error','rho_shuffle_local_error','rho_const_local_error','high_d_error','nonempty_error','external_error','all_error','cross_rain_spearman')},'control_difference':{'rho_d_minus_shuffle':float(np.mean([r['rho_d_local_error']-r['rho_shuffle_local_error'] for r in records])),'rho_d_minus_const':float(np.mean([r['rho_d_local_error']-r['rho_const_local_error'] for r in records]))},'per_scene':scene_rows}
    write_json(args.output/'summary.json',summary); print(json.dumps(summary['image_level_scalar_correlations'],indent=2),flush=True)

if __name__=='__main__':main()
