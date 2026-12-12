import csv, json, hashlib, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from rgb_correction_v1_core import ROOT, STATE, CorrectionHead, digest, image, sha256, setup
from rgb_correction_v1_e4_core import E4Cache, load_cal, rows
from rgb_correction_v1_e5_train import checkpoint_read
from rgb_correction_v1_e5_zero import metric_model
from rgb_correction_v1_evaluate import score_rgb

DOC=Path('/root/autodl-fs/adaptive_transformer/13_E7-v1.1_全图Oracle与条件效用_20261207')
RUN=ROOT/'runs/e7_oracle_v2_formal'; SPEC=DOC/'protocol.json'
PARENTS={s:ROOT/f'runs/rgb_correction_v1_E5_20261203/E5_A/0/{s}/checkpoint_10000.pth' for s in (401,402,403)}
A_FULL=np.array([-.5,0,.25,.5,.75,1,1.25,1.5],dtype=np.float32)
A_GATE=np.array([0,.25,.5,.75,1,1.25,1.5],dtype=np.float32)
M0=0.0001626778643895146; P0=0.005648073494708508

def jdump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(x,indent=2,allow_nan=False))
def csvw(p,rs):
    rs=list(rs); p.parent.mkdir(parents=True,exist_ok=True)
    if not rs:return
    keys=list(dict.fromkeys(k for r in rs for k in r))
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rs)
def starts(L):
    a=list(range(0,max(1,L-32)+1,16)); a.append(L-32); return sorted(set(a))
def windows(h,w): return [(y,x) for y in starts(h) for x in starts(w)]
def choose(vals, alphas):
    out=[]
    for i in range(vals.shape[0]):
        m=float(vals[i].min()); ids=np.flatnonzero(vals[i] <= m+1e-12)
        ids=sorted(ids,key=lambda k:(abs(float(alphas[k])-1),float(alphas[k])))
        out.append(int(ids[0]))
    return np.asarray(out,dtype=np.int64)
def synth():
    assert starts(321)[-1]==289 and starts(481)[-1]==449
    h,w=321,481; ws=windows(h,w); cov=np.zeros((h,w),np.int32)
    for y,x in ws: cov[y:y+32,x:x+32]+=1
    assert cov.min()==1
    assert choose(np.array([[1,0,1,1]],np.float32),A_GATE)[0]==1
    return {'windows_321x481':len(ws),'coverage_min':int(cov.min()),'coverage_max':int(cov.max()),'pass':True}
def bootstrap(scene_rows, key, seed=20261207, n=10000):
    rng=np.random.default_rng(seed); arr=np.asarray([r[key] for r in scene_rows],float); ix=rng.integers(0,len(arr),(n,len(arr))); z=arr[ix].mean(1)
    return {'point':float(arr.mean()),'q025':float(np.quantile(z,.025)),'q975':float(np.quantile(z,.975))}
def action(a,reg,tol):
    if reg<=tol:return 'keep'
    if a<0:return 'reverse'
    if a==0:return 'stop'
    if a<1:return 'downscale'
    if a>1:return 'upscale'
    raise AssertionError((a,reg,tol))
def main():
    setup(20261207); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
    train,dev=rows(); dev=sorted(dev,key=lambda r:r['sample_id']); assert len(dev)==180 and len({r['scene_id'] for r in dev})==30
    source={str(p):sha256(p) for p in [*PARENTS.values(),ROOT/'runs/m3_baseline_rain200l_v2_seed100/best.pth',ROOT/'manifests/rain200l_v1/pairs.jsonl',ROOT/'runs/rpsa_v2_20261117/P1_corrected/predictor.pth',ROOT/'runs/rpsa_v3_20261120/V2/structure_predictor.pth',ROOT/'runs/rgb_correction_v1_20261129/calibration.json']}
    jdump(RUN/'source_lock.json',{'status':'pass','sources':source,'parent_prefix_reference':['48f15b21','7b354d5b','81b05870'],'sealed_test_pixels_read':0,'hash_note':'historical cross-instance output hashes may differ; current source hashes are authoritative'})
    scenes=sorted({r['scene_id'] for r in dev}); rng=np.random.default_rng(20261207); perm=np.array(scenes)[rng.permutation(len(scenes))]; folds=[list(x) for x in np.array_split(perm,5)]
    jdump(RUN/'scene_folds.json',{'seed':20261207,'folds':folds,'sha256':hashlib.sha256(repr(folds).encode()).hexdigest()})
    protocol={'version':'E7-v1.1','status':'locked','A_full':A_FULL.tolist(),'A_gate':A_GATE.tolist(),'M0':M0,'P0':P0,'tol':'max(1e-7,0.01*J0)','window':{'size':32,'stride':16,'reconstruction':'overlap_mean_primary','center_rule':'nearest_center_then_lexicographic'},'images':180,'scenes':30,'patches_per_image_rule':'all valid starts with appended L-32','sealed_test_pixels_read':0,'fold_seed':20261207,'bootstrap_replicates':10000,'gate1':{'lpips_gain_pct_min':.5,'psnr_delta_min':-.05,'ssim_delta_min':-.0005,'mse_relative_max':.01},'code_sha256':sha256(Path(__file__)),'synthetic_checks':synth()}
    jdump(SPEC,protocol); jdump(RUN/'protocol.json',protocol)
    metric=metric_model(); cache=E4Cache(train,dev,load_cal()); all_rows=[]; image_rows=[]; reference_checks=[]
    for seed,parent in PARENTS.items():
        ck=checkpoint_read(parent); head=CorrectionHead(seed).cuda(); head.load_state_dict(ck['head'],strict=True); head.eval(); seedout=RUN/f'seed_{seed}'; seedout.mkdir(exist_ok=True)
        seed_images=[]; t0=time.time()
        for ni,row in enumerate(dev,1):
            with torch.no_grad():
                z,b,_=cache.aligned(row,('zero','zero')); c=head(z); zg,bg,_=cache.aligned(row,('real_r','real_s'))
                assert torch.equal(z[:,:108],zg[:,:108]) and torch.equal(b,bg); assert not z[:,108:].any()
                gt=image(row,'gt').cuda(); h,w=b.shape[-2:]; ws=windows(h,w); d=c
                sid=row['sample_id']; key=sid.replace('/','_'); ref=ROOT/f'runs/rgb_correction_v1_E5_20261203/evaluation/E5_A/0/{seed}/10000/maps/{key}.npz'
                ref_bfile=ROOT/f'runs/rgb_correction_v1_E5_20261203/E5_0/authorized_instance_transition/current_dev_B/{key}'
                ref_cfile=ROOT/f'runs/rgb_correction_v1_E5_20261203/evaluation/E5_A/0/{seed}/10000/maps/{key}'
                b_cur=b[0].cpu().numpy(); c_cur=c[0].cpu().numpy(); ref_checks={}
                if ref_bfile.exists():
                    with np.load(ref_bfile) as q: b_ref=q['B']
                    ref_checks['B_max_abs']=float(np.max(np.abs(b_cur-b_ref))); ref_checks['B_hash_match']=bool(digest(b_cur)==digest(b_ref)); ref_checks['B_within_1e-6']=bool(ref_checks['B_max_abs']<1e-6)
                if ref_cfile.exists():
                    with np.load(ref_cfile) as q: c_ref=q['c']
                    ref_checks['c_max_abs']=float(np.max(np.abs(c_cur-c_ref))); ref_checks['c_hash_match']=bool(digest(c_cur)==digest(c_ref)); ref_checks['c_within_1e-5']=bool(ref_checks['c_max_abs']<1e-5)
                if ref_checks: ref_checks['Y_G_max_abs']=float(np.max(np.abs(np.clip(b_cur+c_cur,0,1)-np.clip(b_ref+c_ref,0,1)))) if 'b_ref' in locals() and 'c_ref' in locals() else None
                reference_checks.append({'seed':seed,'sample_id':sid,**ref_checks})
                gtpatch=torch.cat([gt[...,y:y+32,x:x+32] for y,x in ws]); bpatch=torch.cat([b[...,y:y+32,x:x+32] for y,x in ws]); dpatch=torch.cat([d[...,y:y+32,x:x+32] for y,x in ws]); n=len(ws)
                curves=[]
                for aa in A_FULL:
                    pred=(bpatch+float(aa)*dpatch).clamp(0,1); mse=((pred-gtpatch)**2).flatten(1).mean(1); lp=metric(pred,gtpatch,normalize=True).flatten(); jj=mse/M0+.1*lp/P0
                    curves.append(np.stack([mse.detach().cpu().numpy(),lp.detach().cpu().numpy(),jj.detach().cpu().numpy()]))
                curves=np.stack(curves,axis=1).transpose(2,1,0)
                gate_idx=[int(np.flatnonzero(np.isclose(A_FULL,a))[0]) for a in A_GATE]; gate=curves[:,gate_idx,:]
                fi=choose(curves[:,:,2],A_FULL); gi=choose(gate[:,:,2],A_GATE); j0=curves[:,1,2]; j1=curves[:,5,2]; jfg=curves[np.arange(n),fi,2]; jgg=gate[np.arange(n),gi,2]; tol=np.maximum(1e-7,.01*j0); u1=j0-j1
                np.savez_compressed(seedout/(key+'.npz'),sample_id=sid,scene_id=row['scene_id'],windows=np.asarray(ws,np.int16),curves=curves,alpha_full=A_FULL,alpha_gate=A_GATE,alpha_full_idx=fi,alpha_gate_idx=gi)
                for k,(y,x) in enumerate(ws):
                    af=float(A_FULL[fi[k]]); ag=float(A_GATE[gi[k]]); rf=float(j1[k]-jfg[k]); rg=float(j1[k]-jgg[k]); tt=float(tol[k]); cur='beneficial' if u1[k]>tt else ('harmful' if u1[k]<-tt else 'neutral')
                    all_rows.append({'seed':seed,'sample_id':sid,'scene_id':row['scene_id'],'y':y,'x':x,'alpha_full':af,'alpha_gate':ag,'u1':float(u1[k]),'tol':tt,'regret1_full':rf,'regret1_gate':rg,'current_utility':cur,'action_full':action(af,rf,tt),'action_gate':action(ag,rg,tt),'j0':float(j0[k]),'j1':float(j1[k]),'mse1':float(curves[k,5,0]),'lpips1':float(curves[k,5,1]),'mse0':float(curves[k,1,0]),'lpips0':float(curves[k,1,1])})
                for mode in ('overlap','center'):
                    amap=np.zeros((h,w),np.float32); count=np.zeros((h,w),np.float32)
                    if mode=='center':
                        chosen=np.full((h,w),-1,np.int32); dist=np.full((h,w),np.inf,np.float64)
                        for k,(y,x) in enumerate(ws):
                            Y,X=np.mgrid[y:y+32,x:x+32]; d2=(Y-(y+15.5))**2+(X-(x+15.5))**2; sl=(slice(y,y+32),slice(x,x+32)); old=dist[sl]; oldk=chosen[sl]; take=(d2<old)|((d2==old)&((oldk<0)|((y,x)<np.array(ws)[np.maximum(oldk,0)]).all(axis=-1)))
                            old[take]=d2[take]; oldk[take]=k; dist[sl]=old; chosen[sl]=oldk
                        for k,(y,x) in enumerate(ws): amap[chosen==k]=float(A_GATE[gi[k]])
                    else:
                        for k,(y,x) in enumerate(ws): amap[y:y+32,x:x+32]+=float(A_GATE[gi[k]]); count[y:y+32,x:x+32]+=1
                        assert np.all(count>0); amap/=count
                    pred=(b+torch.from_numpy(amap)[None,None].cuda()*c).clamp(0,1); pp=pred[0].cpu().numpy(); bb=b[0].cpu().numpy(); pre=(b+torch.from_numpy(amap)[None,None].cuda()*c)[0].cpu().numpy(); met=score_rgb(pp,gt[0].cpu().numpy(),pre); met['lpips']=float(metric(pred,gt,normalize=True).mean())
                    seed_images.append({'seed':seed,'sample_id':sid,'scene_id':row['scene_id'],'mode':mode,**met,'alpha_mean':float(amap.mean()),'alpha_min':float(amap.min()),'alpha_max':float(amap.max()),'coverage_min':float(count.min()) if mode=='overlap' else 1.0})
            if ni%15==0: print('E7-A',seed,ni,'/180',round(time.time()-t0),flush=True)
        csvw(seedout/'patch_labels.csv',[r for r in all_rows if r['seed']==seed]); csvw(seedout/'whole_per_image.csv',seed_images); image_rows.extend(seed_images)
    csvw(RUN/'patch_labels_all.csv',all_rows); csvw(RUN/'whole_per_image_all.csv',image_rows)
    gate=[]
    for seed in PARENTS:
        ref=[r for r in image_rows if r['seed']==seed and r['mode']=='overlap']; old={r['sample_id']:r for r in csv.DictReader((ROOT/f'runs/rgb_correction_v1_E5_20261203/evaluation/E5_A/0/{seed}/10000/whole_per_image.csv').open())}
        for r in ref:
            o=old[r['sample_id']]; r['lpips_ref']=float(o['lpips']);r['psnr_ref']=float(o['psnr']);r['ssim_ref']=float(o['ssim']);r['mse_ref']=float(o['mse'])
        bys={}
        for r in ref:bys.setdefault(r['scene_id'],[]).append(r)
        sc=[{'scene_id':s,**{k:float(np.mean([x[k] for x in rr])) for k in ('lpips','psnr','ssim','mse','lpips_ref','psnr_ref','ssim_ref','mse_ref')}} for s,rr in bys.items()]
        csvw(RUN/f'seed_{seed}/whole_per_scene.csv',sc)
        gain=100*(np.mean([x['lpips_ref'] for x in sc])-np.mean([x['lpips'] for x in sc]))/np.mean([x['lpips_ref'] for x in sc]); ps=np.mean([x['psnr']-x['psnr_ref'] for x in sc]); ss=np.mean([x['ssim']-x['ssim_ref'] for x in sc]); mr=np.mean([x['mse'] for x in sc])/np.mean([x['mse_ref'] for x in sc])-1
        diff=[{'lpips_gain_pct':100*(x['lpips_ref']-x['lpips'])/x['lpips_ref'],'psnr_delta':x['psnr']-x['psnr_ref'],'ssim_delta':x['ssim']-x['ssim_ref'],'mse_relative':x['mse']/x['mse_ref']-1} for x in sc]
        ci={k:bootstrap(diff,k) for k in diff[0]}; passed=bool(gain>=.5 and ps>=-.05 and ss>=-.0005 and mr<=.01)
        gate.append({'seed':seed,'lpips_gain_pct':gain,'psnr_delta':ps,'ssim_delta':ss,'mse_relative':mr,'bootstrap':ci,'pass':passed})
    csvw(RUN/'reference_checks.csv',reference_checks)
    result={'status':'complete','gate1_pass':all(x['pass'] for x in gate),'gate1':gate,'reference_checks':{'rows':len(reference_checks),'max_B_abs':max((r.get('B_max_abs',0) for r in reference_checks),default=0.0),'max_c_abs':max((r.get('c_max_abs',0) for r in reference_checks),default=0.0),'max_Y_G_abs':max((r.get('Y_G_max_abs',0) for r in reference_checks),default=0.0),'hash_match_B':sum(r.get('B_hash_match',False) for r in reference_checks),'hash_match_c':sum(r.get('c_hash_match',False) for r in reference_checks),'within_tolerance':all(r.get('B_within_1e-6',True) and r.get('c_within_1e-5',True) and (r.get('Y_G_max_abs') is None or r.get('Y_G_max_abs')<1e-6) for r in reference_checks)},'e7b_executed':False,'e7b_status':'not_started_pending_gate1','sealed_test_pixels_read':0,'rows_patch':len(all_rows),'rows_image':len(image_rows),'sources':source}
    jdump(RUN/'summary.json',result); (DOC/'E7-A报告.md').write_text('# E7-A 全图 Oracle-v2\n\n'+json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    with STATE.open('a') as f:f.write('\n\n## 2026-12-07｜E7-0/E7-A 全图 Oracle-v2\n\n- E7-0 来源、协议、场景折与合成窗口验收已落盘；sealed_test_pixels_read=0。\n- E7-A 已完成三父权重、180 dev 图、全图 32×32/stride16 窗口及 overlap 主重建；详细结果见 `'+str(DOC)+'`。\n- Gate 1='+str(result['gate1_pass'])+'；E7-B 状态='+result['e7b_status']+'。\n')
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__': main()
