"""Input-only E4 forwards complete for every intervention before GT is opened."""
import concurrent.futures,multiprocessing
from rgb_correction_v1_e4_core import *
from rgb_correction_v1_evaluate import score_rgb


def routes(label,condition,with_controls=True):
    defs={'normal':condition}
    if with_controls and label in ['R','S','RS']:
        defs.update({k:tuple(v) for k,v in {
          'R':{'drop_r':('zero','zero'),'mean_r':('mean_r','zero'),'shift_r':('shift_r','zero')},
          'S':{'drop_s':('zero','zero'),'mean_s':('zero','mean_s'),'shift_s':('zero','shift_s')},
          'RS':{'drop_r':('zero','real_s'),'drop_s':('real_r','zero'),'drop_both':('zero','zero'),'mean_r':('mean_r','real_s'),'mean_s':('real_r','mean_s'),'shift_r':('shift_r','real_s'),'shift_s':('real_r','shift_s')}}[label].items()})
    return defs

def input_predictions(cache,row,head,condition,allroutes):
    result={};shared=None;baseline=None
    for mode,route in allroutes.items():
        with torch.no_grad():
            z,b,h=cache.aligned(row,route)
            if shared is None:shared=h['shared'];baseline=h['B']
            assert h['shared']==shared and h['B']==baseline
            c=head(z);pre=b+c;pred=pre.clamp(0,1)
            result[mode]={'c':c[0].cpu().numpy().copy(),'pre':pre[0].cpu().numpy().copy(),'pred':pred[0].cpu().numpy().copy(),'hashes':h}
    with torch.no_grad():
        z,b,h=cache.aligned(row,condition);c=head(z);pred=(b+c).clamp(0,1)
        result['repeat']={'c':c[0].cpu().numpy().copy(),'pred':pred[0].cpu().numpy().copy()}
    return result

def diffstats(a,b):
    d=a.astype(np.float64)-b.astype(np.float64)
    return {'rms':float(np.sqrt(np.mean(d*d))),'mae':float(abs(d).mean()),'max':float(abs(d).max())}

def evaluate_head(cache,seed,label,condition,metric,head,out,controls=True,reproduce=False):
    out.mkdir(parents=True,exist_ok=False);(out/'maps').mkdir();tr,dev=rows()
    mi={r['sample_id']:r for r in json.loads((ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache/index.json').read_text())['images']}
    defs=routes(label,condition,controls);whole=[];qr=[];extra_region_rows=[];dep=[];prior=[];tasks=[];before=object_hash(head.state_dict());head.eval()
    # Score RGB/SSIM with the original metric in independent CPU workers.
    with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
      for i,row in enumerate(dev):
        outputs=input_predictions(cache,row,head,condition,defs)
        key=row['sample_id'].replace('/','_');entry=cache.get(row);b=entry['B'];normal=outputs['normal']
        assert np.isfinite(normal['c']).all();np.savez_compressed(out/'maps'/f'{key}.npz',c=normal['c'])
        oldb=np.load(OLD/'evaluation/T0/maps'/f'{key}.npz')['B'];assert np.array_equal(b,oldb)
        # All modes and true second normal forward are already complete before this GT read.
        y=image(row,'gt').cuda();yy=y[0].cpu().numpy();masksrc=mi[row['sample_id']]
        ids=np.load(ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache'/f'{key}.npz')['full_quadrant_ids']
        assert digest(ids)==masksrc['full_mask_sha256'] and ids.shape==yy.shape[-2:]
        assert row['input']['sha256']==masksrc['input_sha256'] and row['gt']['sha256']==masksrc['gt_sha256']
        masks={q:ids==j for j,q in enumerate(QUADS)};fields={'sample_id':row['sample_id'],'scene_id':row['scene_id']}
        for mode,v in outputs.items():
          if mode=='repeat':continue
          pred,pre,c=v['pred'],v['pre'],v['c']
          with torch.no_grad():lp=float(metric(torch.from_numpy(pred)[None].cuda(),y,normalize=True).mean())
          ce=c.astype(np.float64)-(yy.astype(np.float64)-b.astype(np.float64));dd=pred.astype(np.float64)-b.astype(np.float64)
          r={**fields,'mode':mode,'lpips':lp,'c_sha256':digest(c),'output_sha256':digest(pred),'c_mae':float(abs(c).mean(dtype=np.float64)),'c_mse':float(np.mean(c.astype(np.float64)**2)),
              'actual_correction_mae':float(abs(dd).mean()),'actual_correction_mse':float(np.mean(dd*dd)),'correction_target_mae':float(abs(ce).mean()),'correction_target_mse':float(np.mean(ce*ce)),
              'out_of_range_fraction':float(((pre<0)|(pre>1)).mean()),'out_of_range_magnitude':float(abs(pre.astype(np.float64)-pred.astype(np.float64)).mean()),
              **{k+'_hash':v['hashes'][k] for k in ['shared','B','I','slot_r','slot_s','z']}}
          for ch,name in enumerate('RGB'):
              r.update({name+'_c_bias':float(c[ch].mean(dtype=np.float64)),name+'_c_abs':float(abs(c[ch]).mean(dtype=np.float64)),name+'_c_negative_fraction':float((c[ch]<0).mean()),name+'_c_positive_fraction':float((c[ch]>0).mean())})
          tasks.append((pool.submit(score_rgb,pred,yy,pre),r));qr.extend(region_stats(pred,yy,b,masks,{**fields,'mode':mode,'reference':'T0'}))
          # Small tables retain intervention direction relative to all fixed references.
          for ref in ['parent','0']:
              parentfile=OLD/'evaluation'/f'E2_L_{seed}'/'maps'/f'{key}.npz'
              refpath=parentfile if ref=='parent' else E4/'evaluation/0'/str(seed)/'maps'/f'{key}.npz'
              if refpath.exists():
                  reference_output=np.clip(b+np.load(refpath)['c'],0,1)
                  extra_region_rows.extend(region_stats(pred,yy,reference_output,masks,{**fields,'mode':mode,'reference':ref}))
          diff=diffstats(pred,normal['pred']);cd=diffstats(c,normal['c'])
          dep.append({**fields,'mode':mode,**{'output_'+k:v for k,v in diff.items()},**{'c_'+k:v for k,v in cd.items()}})
        repeat=outputs['repeat'];dep.append({**fields,'mode':'normal_repeat',**{'output_'+k:v for k,v in diffstats(repeat['pred'],normal['pred']).items()},**{'c_'+k:v for k,v in diffstats(repeat['c'],normal['c']).items()}})
        for keyprior in ['r','s']:
            raw=entry[keyprior];v=up(cache.base.tensor(entry,keyprior),cache.meta[row['sample_id']]['padded_shape'],yy.shape[-2:]).cpu().numpy()
            prior.append({**fields,'prior':keyprior,'native_shape':str(raw.shape),'native_sha256':digest(raw),'aligned_sha256':digest(v),'mean':float(v.mean(dtype=np.float64)),'std':float(v.std(dtype=np.float64)),'min':float(v.min()),'max':float(v.max()),'source_sha256':hfile(RAIN if keyprior=='r' else STRUCT)})
        if (i+1)%30==0:print('E4 evaluate',label,seed,i+1,'modes',len(defs),flush=True)
      for future,r in tasks:r.update(future.result());whole.append(r)
    for mode in defs:
        wr=[r for r in whole if r['mode']==mode];q=[r for r in qr if r['mode']==mode];dest=out if mode=='normal' else out/'controls'/mode;dest.mkdir(parents=True,exist_ok=True)
        csv_write(dest/'whole_per_image.csv',wr);csv_write(dest/'whole_per_scene.csv',summarize_scenes(wr));csv_write(dest/'quadrants_per_image.csv',q);csv_write(dest/'quadrants_per_scene.csv',summarize_scenes(q,True))
    csv_write(out/'extra_reference_intervention_regions.csv',extra_region_rows);csv_write(out/'dependency_per_image.csv',dep);csv_write(out/'prior_per_image.csv',prior)
    use={}
    for name,i in [('r',0),('s',1)]:
        active=condition[i]!='zero';drop='drop_'+name
        if active and drop in defs:
            ds=summarize_scenes([r for r in dep if r['mode']==drop]);ns=summarize_scenes([r for r in dep if r['mode']=='normal_repeat'])
            noise=float(np.mean([r['output_rms'] for r in ns]));D=float(np.mean([r['output_rms'] for r in ds]));threshold=max(10*noise,1e-8)
            use[name]={'active':True,'mean_scene_drop_RMS':D,'mean_scene_repeat_RMS':noise,'threshold':threshold,'scenes_above_threshold':sum(r['output_rms']>threshold for r in ds),'pass':D>threshold}
    assert object_hash(head.state_dict())==before and cache.frozen_hashes()==cache.frozen_initial
    normalrows=[r for r in whole if r['mode']=='normal'];s={'status':'complete','seed':seed,'condition':label,'images':180,'scenes':30,'modes':list(defs),'scored_outputs':len(whole),'usage':use,
      'means':{k:float(np.mean([r[k] for r in normalrows])) for k in ['lpips','mse','psnr','ssim','pre_mse','pre_psnr']},'head_hash_before':before,'head_hash_after':object_hash(head.state_dict()),'prediction_all_controls_before_GT':True,'normal_repeat_actual_forward':True,'frozen_hashes':cache.frozen_hashes(),'optimizer_updates':0,'max_identity_error':max(r['identity_error'] for r in qr)}
    if reproduce:
        expected={r['sample_id']:r for r in csv.DictReader((E3/'evaluation'/'0'/str(seed)/'whole_per_image.csv').open())}
        tol={'lpips':1e-10,'psnr':1e-8,'ssim':1e-10,'mse':1e-12};rr=[]
        for r in normalrows:
            ref=expected[r['sample_id']];rr.append({'sample_id':r['sample_id'],'output_hash_match':r['output_sha256']==ref['output_sha256'],'c_hash_match':r['c_sha256']==ref['c_sha256'],**{k+'_error':abs(r[k]-float(ref[k])) for k in tol},'metrics_pass':all(abs(r[k]-float(ref[k]))<=v for k,v in tol.items())})
        csv_write(out/'reproduction.csv',rr);assert all(r['metrics_pass'] and r['output_hash_match'] and r['c_hash_match'] for r in rr),'parent full-image reproduction failed'
        s['reproduced_all180']=True
    write_json(out/'summary.json',s);cache.flush();return s

def evaluate_checkpoint(cache,seed,label,condition,metric,checkpoint_path,out_path,controls=None,reproduce=False):
    saved=torch.load(checkpoint_path,map_location="cpu",weights_only=False)
    head=CorrectionHead(seed).cuda();head.load_state_dict(saved["head"]);head.eval()
    if controls is None: controls=label in ["R","S","RS"]
    return evaluate_head(cache,seed,label,condition,metric,head,Path(out_path),controls=controls,reproduce=reproduce)

def evaluate_endpoint(cache,seed,label,condition,metric,stage="E4_B"):
    return evaluate_checkpoint(cache,seed,label,condition,metric,E4/stage/label/str(seed)/"final.pth",E4/"evaluation"/stage/label/str(seed),controls=stage=="E4_B")
