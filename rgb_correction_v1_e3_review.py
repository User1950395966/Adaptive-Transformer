"""Independent E3 artifact review. Own scene arithmetic/decision; imports no model or finalizer."""
import csv,hashlib,json,random,statistics
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path('/root/autodl-tmp/adaptive_transformer');RUN=ROOT/'runs/rgb_correction_v1_E3_20261129';OLD=ROOT/'runs/rgb_correction_v1_20261129';SEEDS=[401,402,403]

def csvrows(p):return list(csv.DictReader(p.open()))
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def scene(label,seed):
    path=OLD/'evaluation/T0' if label=='T0' else OLD/'evaluation'/f'E2_L_{seed}' if label=='parent' else RUN/'evaluation'/label/str(seed)
    rr=csvrows(path/'whole_per_image.csv');groups={}
    for r in rr:groups.setdefault(r['scene_id'],[]).append(r)
    assert len(groups)==30 and all(len(r)==6 for r in groups.values())
    return {k:{m:statistics.fmean(float(r[m]) for r in v) for m in ['mse','psnr','ssim','lpips']} for k,v in groups.items()}
def measured(c,r,s,n=10000):
    a=scene(c,s);b=scene(r,s);keys=sorted(a);assert keys==sorted(b);ids=np.random.default_rng(20261129).integers(0,30,(n,30));out={}
    for m in ['lpips','mse','psnr','ssim']:
        x=np.array([a[k][m] for k in keys]);y=np.array([b[k][m] for k in keys]);relative=m in ['mse','lpips']
        p=statistics.fmean(x)/statistics.fmean(y)-1 if relative else statistics.fmean(x-y)
        d=x[ids].mean(1)/y[ids].mean(1)-1 if relative else (x-y)[ids].mean(1)
        out[m]={'point':p,'mu_C':statistics.fmean(x),'mu_ref':statistics.fmean(y),**{k:float(np.quantile(d,q)) for k,q in [('q025',.025),('q975',.975),('q05',.05),('q95',.95),('q99',.99),('qB',1-.05/12)]}}
    return out

def pixel(v):return v['psnr']['point']>=-.05 and v['psnr']['q05']>-.05 and v['ssim']['point']>=-.0005 and v['ssim']['q05']>-.0005 and v['mse']['point']<=.01 and v['mse']['q95']<.01

def review():
    d=json.loads((RUN/'E3_A/decision/decision.json').read_text());allcalc={};maxerr=0.;elig={};gains={};coverage={};maps_checked=0;maxsse=0.
    for phase in ['E3_A']+(['E3_B'] if d['selected_candidate'] else []):
        ints=csvrows(RUN/phase/'decision/intervals.csv')
        for row in ints:
            key=(row['candidate'],row['reference'],int(row['seed']),int(row['resamples']))
            if key not in allcalc:allcalc[key]=measured(*key)
            v=allcalc[key][row['metric']]
            for k,x in v.items():
                err=abs(float(row[k])-x);maxerr=max(maxerr,err);assert err<2e-13,(key,k,err)
    for label in ['R','S','RS']:
        ss=[];gg=[]
        for seed in SEEDS:
            z=measured(label,'0',seed);t=measured(label,'T0',seed);lp=z['lpips'];p=lp['mu_C']<=.9975*lp['mu_ref'];ci=lp['q99']<0
            ev=json.loads((RUN/'evaluation'/label/str(seed)/'summary.json').read_text());train=json.loads((RUN/'E3_A'/label/str(seed)/'summary.json').read_text())
            usage=True
            deps=csvrows(RUN/'evaluation'/label/str(seed)/'dependency_per_image.csv')
            logs=csvrows(RUN/'E3_A'/label/str(seed)/'training.csv')
            def depmean(mode):
                g={}
                for r in deps:
                    if r['mode']==mode:g.setdefault(r['scene_id'],[]).append(float(r['output_rms']))
                assert len(g)==30 and all(len(v)==6 for v in g.values())
                return statistics.fmean(statistics.fmean(v) for v in g.values())
            for tag,name in [('r','rain'),('s','structure')]:
                if tag in ev['usage']:
                    D=depmean('drop_'+tag);N=depmean('normal_repeat');u=D>max(10*N,1e-8)
                    assert abs(D-ev['usage'][tag]['mean_scene_drop_RMS'])<1e-18 and u==ev['usage'][tag]['pass']
                    assert float(logs[0][name+'_grad_l2'])>0 and float(logs[0][name+'_delta_l2'])>0 and float(logs[0][name+'_exp_avg_sq_l2'])>0
                    usage &= u and train['slot_final'][name]['weight_l2']>0 and train['first_learning_pass']
            ok=p and ci and pixel(z) and pixel(t) and t['lpips']['mu_C']<=.995*t['lpips']['mu_ref'] and t['lpips']['q95']<0 and usage
            assert ok==next(s['eligible'] for s in d['candidates'][label]['seeds'] if s['seed']==seed)
            ss.append(ok);gg.append(1-lp['mu_C']/lp['mu_ref'])
        elig[label]=all(ss);gains[label]=min(gg)
    if elig['R'] and elig['S']:choice='R' if abs(gains['R']-gains['S'])<=1e-12 or gains['R']>gains['S'] else 'S'
    elif elig['R']:choice='R'
    elif elig['S']:choice='S'
    else:choice='RS' if elig['RS'] else None
    assert choice==d['selected_candidate']
    if choice:
        bd=json.loads((RUN/'E3_B/decision/decision.json').read_text());passes=[]
        for r in bd['family']:
            if not r['executed']:assert r['status']=='NA';continue
            for seed in SEEDS:
                v=measured(r['real'],r['control'],seed,50000);ok=v['lpips']['point']<0 and v['lpips']['qB']<0 and pixel(v)
                assert ok==next(z['pass'] for z in r['seeds'] if z['seed']==seed);passes.append(ok)
        assert all(passes)==bd['all_selected_controls_and_seeds_pass']
    # Prefix and extension sample descriptors are independently regenerated from manifest metadata.
    manifest=[json.loads(t) for t in (ROOT/'manifests/rain200l_v1/pairs.jsonl').read_text().splitlines()];tr=sorted([r for r in manifest if r['project_split']=='train'],key=lambda r:r['sample_id']);dev={r['sample_id']:r for r in manifest if r['project_split']=='dev'}
    for seed in SEEDS:
        rng=random.Random(seed);rr=csvrows(RUN/'sampling'/f'{seed}_2000.csv');expected=[]
        for step in range(1,2001):
            for item in range(8):
                r=tr[rng.randrange(len(tr))];expected.append({'step':str(step),'item':str(item),'sample_id':r['sample_id'],'y':str(rng.randint(3,r['input']['height']-131)),'x':str(rng.randint(3,r['input']['width']-131))})
        assert rr==expected
    # All normal c maps reconstruct exact prediction hashes and region SSE independently.
    for folder in sorted((RUN/'evaluation').glob('*/*')):
        if not (folder/'summary.json').exists():continue
        rr=csvrows(folder/'whole_per_image.csv');reg={(r['sample_id'],r['quadrant']):r for r in csvrows(folder/'quadrants_per_image.csv')};assert len(rr)==180 and len(reg)==720
        for row in rr:
            sid=row['sample_id'];m=dev[sid];key=sid.replace('/','_');b=np.load(OLD/'evaluation/T0/maps'/f'{key}.npz')['B'];c=np.load(folder/'maps'/f'{key}.npz')['c']
            assert b.dtype==c.dtype==np.float32;pred=np.clip(b+c,0,1);assert digest(c)==row['c_sha256'] and digest(pred)==row['output_sha256']
            with Image.open(ROOT/'datasets/Rain200L'/m['gt_path']) as im:y=(np.array(im).astype(np.float32)/255).transpose(2,0,1)
            e=pred.astype(np.float64)-y.astype(np.float64);mse=float((e*e).mean());assert abs(mse-float(row['mse']))<1e-12
            ids=np.load(ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache'/f'{key}.npz')['full_quadrant_ids']
            for qi,q in enumerate(['RH_SH','RH_SL','RL_SH','RL_SL']):
                z=reg[(sid,q)];mask=ids==qi;assert int(z['valid_count'])==int(mask.sum());error=abs(float((e[:,mask]**2).sum())-float(z['sse']));maxsse=max(maxsse,error);assert error<1e-10
            maps_checked+=1
        coverage[str(folder.relative_to(RUN/'evaluation'))]=len(rr)
    # Every training run uses exact common tensors across all conditions within a seed.
    updates=0
    for seed in SEEDS:
        ref=csvrows(RUN/'E3_A/0'/str(seed)/'training.csv')
        folders=list((RUN/'E3_A').glob('*/'+str(seed)))+list((RUN/'E3_B').glob('*/'+str(seed)))
        for folder in folders:
            if not (folder/'training.csv').exists():continue
            logs=csvrows(folder/'training.csv');assert len(logs)==500;updates+=500
            for a,b in zip(ref,logs):assert all(a[k]==b[k] for k in ['z_first108_hash','B_hash','Y_hash','descriptors_hash'])
    result={'status':'pass','selected_candidate_independent':choice,'eligible_independent':elig,'max_interval_arithmetic_error':maxerr,'normal_outputs_FP32_reconstructed':maps_checked,'region_SSE_checks':maps_checked*4,'max_SSE_difference':maxsse,'evaluation_coverage':coverage,'optimizer_updates_verified':updates,'sampling_descriptors_reconstructed':48000,'extra_optimizer_updates':0,'uses_finalizer_or_model_code':False,'sealed_test_pixels_read':0}
    (RUN/'independent_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':review()
