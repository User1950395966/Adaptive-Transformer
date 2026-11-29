"""Full-image locked RGB/LPIPS scores, exact quadrants and signed correction evidence."""
import concurrent.futures,multiprocessing
from rgb_correction_v1_core import *
from metrics import evaluate,mse_psnr
from rpsa_v4_common import gt_maps


def score_rgb(pred,gt,pre):
    scores=evaluate(pred.transpose(1,2,0),gt.transpose(1,2,0),'project_rgb_float')
    mse,psnr=mse_psnr(pre.transpose(1,2,0),gt.transpose(1,2,0),1)
    return {**scores,'pre_mse':mse,'pre_psnr':psnr}


def summarize_scenes(rows,regional=False):
    groups={}
    for r in rows:groups.setdefault((r['scene_id'],r.get('quadrant')),[]).append(r)
    result=[]
    for (scene,quad),rr in groups.items():
        z={'scene_id':scene,'images':len(rr)}
        if quad:z['quadrant']=quad
        for k in rr[0]:
            if k in ['sample_id','scene_id','quadrant','output_sha256','c_sha256','na_reason']:continue
            if all(isinstance(r.get(k),(int,float)) for r in rr):z[k]=float(np.mean([r[k] for r in rr]))
        if regional:
            n=sum(r['valid_count'] for r in rr);z['valid_count']=n
            for k in ('mse','mae','bias'):
                z[k]=sum(r[k]*r['valid_count'] for r in rr if r[k] is not None)/n if n else None
        result.append(z)
    return result


def region_stats(rgb,gt,base,masks,fields):
    rgb=rgb.astype(np.float64);gt=gt.astype(np.float64);base=base.astype(np.float64)
    e=rgb-gt;e0=base-gt;d=rgb-base;pixels=rgb.shape[-2]*rgb.shape[-1];rows=[]
    for q,mask in masks.items():
        n=int(mask.sum());a=e[:,mask];a0=e0[:,mask];dd=d[:,mask];sse=float((a*a).sum());cross=float((2*a0*dd).sum());energy=float((dd*dd).sum());diff=sse-float((a0*a0).sum())
        identity=abs(cross+energy-diff)/(3*pixels);assert identity<=1e-12
        rows.append({**fields,'quadrant':q,'valid_count':n,'fraction':n/pixels,'sse':sse,'mse':sse/(3*n) if n else None,
            'mae':float(abs(a).mean()) if n else None,'bias':float(a.mean()) if n else None,'contribution':sse/(3*pixels),'delta_contribution':diff/(3*pixels),
            'cross_contribution':cross/(3*pixels),'energy_contribution':energy/(3*pixels),'identity_error':identity,'na_reason':'' if n else 'empty_region'})
    assert abs(sum(r['contribution'] for r in rows[:4])-float((e*e).mean()))<=1e-12
    return rows


def evaluate_endpoint(cache,dev,head,label,cal,metric):
    out=RUN/'evaluation'/label;out.mkdir(parents=True,exist_ok=False);(out/'maps').mkdir();whole=[];regions=[];increment=[];tasks=[]
    before=module_hash(head.state_dict().items()) if head is not None else None
    if head is not None:head.eval()
    thresholds=json.loads((RUN/'regions.json').read_text())['thresholds']
    # Old full-grid masks are regenerated from the exact frozen definitions and checked.
    mask_index={r['sample_id']:r for r in json.loads((ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache/index.json').read_text())['images']}
    with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
      for i,row in enumerate(dev):
        # Complete input-only prediction before GT read/scoring.
        with torch.no_grad():
            z,b=cache.aligned(row,cal)
            if head is not None:c=head(z)
            elif label=='constant':c=b.new_tensor(cal['c_bar'])[None,:,None,None].expand_as(b)
            else:c=torch.zeros_like(b)
            pre=b+c;pred=pre.clamp(0,1);cc=c[0].cpu().numpy();bb=b[0].cpu().numpy();pp=pred[0].cpu().numpy();pr=pre[0].cpu().numpy()
            assert torch.isfinite(c).all()
            key=row['sample_id'].replace('/','_')
            if label=='T0':np.savez_compressed(out/'maps'/f'{key}.npz',B=bb)
            elif label!='constant':np.savez_compressed(out/'maps'/f'{key}.npz',c=cc)
            # Equivalent FP32 combination: c plus shared T0 B exactly reconstructs pre/clamp.
            y=image(row,'gt').cuda();yy=y[0].cpu().numpy();lp=float(metric(pred,y,normalize=True).mean())
            source=mask_index[row['sample_id']]
            maskpath=ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache'/f'{key}.npz'
            with np.load(maskpath) as saved_mask:ids=saved_mask['full_quadrant_ids']
            assert sha256(REGIONS)==sha256(RUN/'regions.json')
            assert ids.dtype==np.uint8 and ids.shape==yy.shape[-2:] and (ids<4).all()
            assert digest(ids)==source['full_mask_sha256'] and row['input']['sha256']==source['input_sha256'] and row['gt']['sha256']==source['gt_sha256']
            masks={q:ids==qi for qi,q in enumerate(QUADS)}
        d=pp.astype(np.float64)-bb.astype(np.float64);target=yy.astype(np.float64)-bb.astype(np.float64);ce=cc.astype(np.float64)-target
        fields={'sample_id':row['sample_id'],'scene_id':row['scene_id']}
        record={**fields,'lpips':lp,'correction_target_mae':float(abs(ce).mean()),'correction_target_mse':float((ce*ce).mean()),
            'correction_mae':float(abs(cc.astype(np.float64)).mean()),'correction_mse':float((cc.astype(np.float64)**2).mean()),
            'actual_correction_mae':float(abs(d).mean()),'actual_correction_mse':float((d*d).mean()),'out_of_range_fraction':float(((pr<0)|(pr>1)).mean()),
            'out_of_range_magnitude':float(abs(pr.astype(np.float64)-pp.astype(np.float64)).mean()),'c_sha256':digest(cc),'output_sha256':digest(pp)}
        for ch,name in enumerate('RGB'):
            record.update({f'c_{name}_bias':float(cc[ch].mean(dtype=np.float64)),f'c_{name}_abs_mean':float(abs(cc[ch]).mean(dtype=np.float64)),f'c_{name}_negative':float((cc[ch]<0).mean()),f'c_{name}_positive':float((cc[ch]>0).mean()),f'c_{name}_zero':float((cc[ch]==0).mean())})
        regions.extend(region_stats(pp,yy,bb,masks,fields))
        if label.startswith('E2_L_'):
            pfile=RUN/'evaluation'/label.replace('E2_L_','E2_P_')/'maps'/f'{key}.npz'
            if pfile.exists():
                pc=np.load(pfile)['c'];pout=np.clip(bb+pc,0,1)
                unions={**masks,'RH_union':masks['RH_SH']|masks['RH_SL'],'SH_union':masks['RH_SH']|masks['RL_SH']}
                increment.extend(region_stats(pp,yy,pout,unions,fields))
        tasks.append((pool.submit(score_rgb,pp,yy,pr),record))
        if (i+1)%30==0:print('evaluate',label,i+1,'/180',flush=True)
      for future,r in tasks:r.update(future.result());whole.append(r)
    csv_write(out/'whole_per_image.csv',whole);csv_write(out/'whole_per_scene.csv',summarize_scenes(whole))
    csv_write(out/'quadrants_per_image.csv',regions);csv_write(out/'quadrants_per_scene.csv',summarize_scenes(regions,True))
    if increment:csv_write(out/'increment_vs_P_per_image.csv',increment);csv_write(out/'increment_vs_P_per_scene.csv',summarize_scenes(increment,True))
    # Calibration-window evaluation uses the same frozen full-image feature pipeline.
    if head is not None:
        train_windows=[]
        with torch.no_grad():
          for j,r in enumerate(csv.DictReader((RUN/'calibration_windows.csv').open())):
            desc={'sample_id':r['sample_id'],'y':int(r['y']),'x':int(r['x'])};z,b,y,_=cache.batch([desc],cal);c=head(z)[...,3:-3,3:-3]
            train_windows.append({'sample_id':r['sample_id'],'scene_id':r['scene_id'],'mse':float((b+c-y).double().square().mean()),'lpips':float(metric((b+c).clamp(0,1),y,normalize=True).mean())})
            if (j+1)%270==0:print('calibration endpoint',label,j+1,'/1620',flush=True)
        csv_write(out/'calibration_per_image.csv',train_windows);csv_write(out/'calibration_per_scene.csv',summarize_scenes(train_windows))
    after=module_hash(head.state_dict().items()) if head is not None else None;assert before==after
    assert cache.frozen_initial==cache.frozen_hashes()
    summary={'status':'complete','label':label,'images':len(whole),'scenes':30,'head_hash_before':before,'head_hash_after':after,
        'means':{k:float(np.mean([r[k] for r in whole])) for k in ['lpips','mse','psnr','ssim','pre_mse','pre_psnr']},'frozen_hashes':cache.frozen_hashes(),
        'max_direction_identity_error':max(r['identity_error'] for r in regions),'calibration_sha256':sha256(RUN/'calibration.json'),
        'regions_sha256':sha256(RUN/'regions.json'),'mask_source_verified':True,'prediction_before_GT':True,'optimizer_updates':0,
        'map_storage':'c FP32 + shared evaluation/T0/maps B FP32; pre=B+c, hat=clip(pre); constant c exactly calibration.c_bar'}
    write_json(out/'summary.json',summary);cache.flush();return whole
