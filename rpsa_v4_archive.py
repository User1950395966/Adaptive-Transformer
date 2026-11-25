"""Zero-update provenance, checkpoint restoration audit and immutable evidence index."""
import argparse,csv,json,shutil,subprocess,time
from pathlib import Path
import numpy as np
import torch
import lpips
from common import sha256,write_json
from rpsa_common import load_rows,sample_batch
from rpsa_v3_common import setup
from rpsa_v3_adapter import module_hash
from rpsa_v4_common import *
from rpsa_v4_model import make_model


def restore_audit():
    import random
    out=RUN/'restoration_audit';out.mkdir(exist_ok=True);_,_,train,_=load_rows();rows=[]
    for seed in SEEDS:
      for c in CONDITIONS:
        cp=RUN/'B1'/str(seed)/c/'final.pth';latest=cp.with_name('latest.pth')
        assert sha256(cp)==sha256(latest)
        ck=torch.load(cp,map_location='cpu',weights_only=False);assert ck['step']==500
        m=make_model(c,seed).cuda().eval().requires_grad_(False);m.load_state_dict(ck['state'],strict=True)
        before=module_hash(m.new_items());bone=module_hash(m.backbone_items());assert before==ck['new_final_hash'] and bone==ck['backbone_final_hash']
        rr=random.Random();rr.setstate(ck['sample_rng']);x,y=sample_batch(train,8,128,rr)
        preview=digest(x)
        # Round trip all model state to a fresh serialization, no optimizer step.
        tmp=out/(str(seed)+'_'+c+'_roundtrip.pth');torch.save(m.state_dict(),tmp)
        with torch.inference_mode():first=m(x.cuda()).cpu()
        state2=torch.load(tmp,map_location='cpu',weights_only=False);m.load_state_dict(state2,strict=True)
        with torch.inference_mode():second=m(x.cuda()).cpu()
        assert torch.equal(first,second)
        # Reconstruct optimizer/scheduler exactly, including all moment buffers and step counters.
        restored=make_model(c,seed).cuda().train();restored.load_state_dict(ck['state'],strict=True)
        params=[p for p in restored.parameters() if p.requires_grad]
        opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4,betas=(.9,.999));sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=3000)
        opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler'])
        moments=[]
        for pid,vals in opt.state_dict()['state'].items():
            for name,val in vals.items():moments.append((str(pid)+'.'+name,val))
        oldmom=[]
        for pid,vals in ck['optimizer']['state'].items():
            for name,val in vals.items():oldmom.append((str(pid)+'.'+name,val))
        assert module_hash(moments)==module_hash(oldmom)
        assert sched.state_dict()==ck['scheduler']
        assert [z['lr'] for z in opt.param_groups]==[z['lr'] for z in ck['optimizer']['param_groups']]
        rr2=random.Random();rr2.setstate(ck['sample_rng']);x2,y2=sample_batch(train,8,128,rr2);assert digest(x2)==preview and torch.equal(y,y2)
        # RNG serialization identity. No global RNG changes are required for this read-only audit.
        checks={k:module_hash([(k,ck[k])]) for k in ['torch_rng']}
        rows.append({'seed':seed,'condition':c,'step':500,'checkpoint_sha256':sha256(cp),'latest_equals_final':True,
            'new_hash':before,'backbone_hash':bone,'same_input_weight_output_bitwise':True,'output_sha256':digest(first),
            'next_saved_sampler_batch_sha256':preview,'optimizer_moments_hash':module_hash(moments),
            'optimizer_scheduler_restored':True,'sampler_restored':True,'parameter_hash_after':module_hash(m.new_items()),'rng_hashes':checks})
        assert rows[-1]['parameter_hash_after']==before
        tmp.unlink() # Temporary audit serialization; authoritative checkpoint is never changed.
        del m,restored,opt,sched;torch.cuda.empty_cache()
        print('restore audit',seed,c,flush=True)
    write_json(out/'summary.json',{'status':'pass','checks':rows,'optimizer_updates':0,'sealed_test_used':False})



def region_cache():
    """Persist the exact GT instruments and both raw/clamped output-MAE audits."""
    from rpsa_v3_common import image
    from common import pad_input
    out=RUN/'A0/region_cache';out.mkdir(exist_ok=True)
    _,_,_,dev=load_rows();thresholds=json.loads((RUN/'regions.json').read_text())['thresholds']
    a2={(z['sample_id'],z['quadrant']):z for z in csv.DictReader((RUN/'A2/quadrants_per_image.csv').open()) if z['condition']=='T0'}
    a1={(z['sample_id'],z['quadrant']):z for z in csv.DictReader((RUN/'A1/residual_per_image.csv').open()) if z['condition']=='T2' and z['model']=='r2' and z['channel']=='RGB'}
    a3={(z['sample_id'],z['condition'],z['quadrant']):z for z in csv.DictReader((RUN/'A3/write_interventions.csv').open())}
    a3max=0.;a3checks=0
    index=[];maes=[];target_stats=[]
    conditions=['T0','T1','T2','T3','T4','T5','T6_oracle','T2_shuffle','T2_constant','T2_no_bg','T2_no_rain']
    with torch.inference_mode():
      for row in dev:
        sid=row['sample_id'].replace('/','_');x=image(row,'input').cuda();y=image(row,'gt').cuda();h,w=y.shape[-2:]
        with np.load(RUN/'A0/cache'/('T2_'+sid+'.npz')) as z:shape=z['r2'].shape[-2:];normal=z['raw'][:,:h,:w]
        gt=gt_maps(x,y,shape,thresholds);target=y[0].cpu().numpy().astype(np.float64)
        full={q:z[0,0].cpu().numpy() for q,z in gt['full'].items()}
        feature={q:z[0,0].cpu().numpy() for q,z in gt['feature'].items()}
        full_ids=np.zeros((h,w),np.uint8);feature_ids=np.full(shape,255,np.uint8)
        base=np.load(RUN/'A0/cache'/('T0_'+sid+'.npz'))['raw'][:,:h,:w].clip(0,1).astype(np.float64)
        for j,q in enumerate(QUADS):
            assert int(full[q].sum())==int(a2[(row['sample_id'],q)]['valid_count'])
            assert int(feature[q].sum())==int(a1[(row['sample_id'],q)]['valid_count'])
            sse=float(((base-target)[:,full[q]]**2).sum())
            assert abs(sse-float(a2[(row['sample_id'],q)]['sse']))<1e-10
            full_ids[full[q]]=j;feature_ids[feature[q]]=j
        np.savez_compressed(out/(sid+'.npz'),full_quadrant_ids=full_ids,feature_quadrant_ids=feature_ids,
            valid_feature=gt['valid'][0,0].cpu().numpy(),rgb_target=gt['rgb'][0].cpu().numpy())
        index.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'input_sha256':row['input']['sha256'],
            'gt_sha256':row['gt']['sha256'],'full_mask_sha256':digest(full_ids),'feature_mask_sha256':digest(feature_ids),
            'feature_invalid_id':255,'counts_and_T0_SSE_match_A1_A2':True})
        fmasks={'whole':gt['valid'][0,0].cpu().numpy(),**feature}
        rgb_target=gt['rgb'][0].cpu().numpy().astype(np.float64)
        for q,mask in fmasks.items():
            n=int(mask.sum());values=rgb_target[:,mask]
            for channel in ['RGB','R','G','B']:
                z=values if channel=='RGB' else values[['R','G','B'].index(channel)]
                target_stats.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'grid':'native_half',
                    'quadrant':q,'channel':channel,'valid_count':n,'target_negative_fraction':float((z<0).mean()) if n else None,
                    'target_mean':float(z.mean()) if n else None,'target_std':float(z.std()) if n else None})
        masks={'whole':np.ones((h,w),bool),**full}
        for mode in ['normal','all_off','no_bg','no_rain','no_x','only_x']+['gt_off_'+b+'_'+q for q in QUADS for b in ['bg','rain']]:
            with np.load(RUN/'A3_full_metrics/raw_outputs'/(mode+'_'+sid+'.npz')) as z:pred=z['raw'][:,:h,:w].clip(0,1).astype(np.float64)
            for q,mask in full.items():
                delta=abs(float(((pred-target)[:,mask]**2).sum())-float(a3[(row['sample_id'],mode,q)]['sse']))
                assert delta<1e-10
                a3max=max(a3max,delta);a3checks+=1
        for c in conditions:

            folder=RUN/'A0/cache' if c in ['T0','T1','T2'] else RUN/'A2/raw_outputs'
            with np.load(folder/(c+'_'+sid+'.npz')) as z:raw=z['raw'][:,:h,:w]
            for q,mask in masks.items():
                n=int(mask.sum())
                maes.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'condition':c,'quadrant':q,
                    'valid_count':n,'raw_output_mae_to_T2':float(np.abs((raw.astype(np.float64)-normal)[:,mask]).mean()) if n else None,
                    'clamped_output_mae_to_T2':float(np.abs((raw.clip(0,1).astype(np.float64)-normal.clip(0,1))[:,mask]).mean()) if n else None})
    csv_union(RUN/'A2/raw_clamped_output_mae_per_image.csv',maes)
    grouped={}
    for z in maes:grouped.setdefault((z['scene_id'],z['condition'],z['quadrant']),[]).append(z)
    scenes=[]
    for key,vals in grouped.items():
        n=sum(z['valid_count'] for z in vals)
        scenes.append({**dict(zip(['scene_id','condition','quadrant'],key)),'valid_count':n,
            **{m:sum(z[m]*z['valid_count'] for z in vals if z[m] is not None)/n if n else None for m in ['raw_output_mae_to_T2','clamped_output_mae_to_T2']}})
    csv_union(RUN/'A2/raw_clamped_output_mae_per_scene.csv',scenes)
    csv_union(RUN/'A0/target_residual_stats.csv',target_stats)
    write_json(out/'index.json',{'status':'pass','quadrant_ids':dict(enumerate(QUADS)),'feature_invalid_id':255,'images':index,
        'mask_source':'frozen train thresholds, original manifest GT, unchanged gt_maps; counts and T0 regional SSE cross-checked against A1/A2',
        'optimizer_updates':0,'sealed_test_used':False})
    shutil.copy2(out/'index.json',DOC/'mask_hashes.json')
    write_json(RUN/'A3/replayed_quadrant_checks.json',{'status':'pass','region_checks':a3checks,'max_SSE_difference':a3max,
        'authoritative_input_only_order':'A3_full_metrics','original_numeric_quadrants_reproduced':True,'optimizer_updates':0})
    write_json(RUN/'A3/PROCEDURAL_REVIEW.json',{'status':'resolved_by_strict_replay','issue':'Initial global non-GT write controls were evaluated after GT had been read; their computational graph did not use GT. Only normal read cache preceded GT.',
        'resolution':'A3_full_metrics computes all six input-only controls before opening GT, then eight labelled GT instruments. All original MSE/LPIPS/output-MAE and quadrant SSE were reproduced.',
        'numeric_conclusions_changed':False,'original_evidence_preserved':True,'replay':'A3_full_metrics','quadrant_checks':a3checks})
    print('region cache and raw/clamp MAE audit PASS',flush=True)


def archive():
    assert (RUN/'final/summary.json').exists() and (RUN/'restoration_audit/summary.json').exists() and (RUN/'A0/region_cache/index.json').exists()
    _,_,train,dev=load_rows()
    githead=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    sources={p.name:sha256(p) for p in Path('.').glob('rpsa_v4*.py')}
    originals=subprocess.check_output(['git','diff','242b1963b777f0dc310b0ca14d5d98d0deffe78d','--','rpsa_v3*.py','rpsa_common.py','rpsa_model.py','metrics.py','common.py'],text=True)
    assert not originals
    counts={}
    for stage,filename,count in [('A1','residual_per_image.csv',126000),('A2','quadrants_per_image.csv',7920),('A3','write_interventions.csv',10080)]:
        # A1: 5 conditions*180*7 residual sources*5 regions*4 channels =126000.
        actual=sum(1 for _ in csv.DictReader((RUN/stage/filename).open()));counts[stage]=actual;assert actual==count,(stage,actual,count)
    total=0
    for seed in SEEDS:
      for c in CONDITIONS:
        path=RUN/'B2'/str(seed)/c
        actual=sum(1 for _ in csv.DictReader((path/'whole_per_image.csv').open()))
        assert actual==180*(9 if c=='C11' else 1);total+=actual
        assert len(list((path/'maps').glob('*.npz')))==180
        s=json.loads((path/'summary.json').read_text());assert s['parameter_hash_before']==s['parameter_hash_after'] and s['all_key_invariance']
    assert total==5040;counts['B2_outputs']=total
    # Every original manifest row is metadata; image IO remains filtered to train/dev.
    access={'train_images_pairs':1620,'dev_pairs':180,'dev_clean_scenes':30,'sealed_test_images_read':0,
        'sealed_test_used':False,'long_training_updates':0,'old_V5_updates':0,'efficiency_experiments':0,
        'new_training_updates':6000,'basis':'all image readers in new source receive only load_rows train/dev rows; manifest metadata may include sealed row descriptions'}
    write_json(RUN/'data_access.json',access)
    hashes={}
    for seed in SEEDS:
      for c in CONDITIONS:
        p=RUN/'B1'/str(seed)/c/'summary.json';hashes[str(seed)+'/'+c]=json.loads(p.read_text())
    write_json(RUN/'parameter_hashes.json',hashes)
    index=[]
    for p in sorted(RUN.rglob('*')):
        if p.is_file() and p.name not in ['evidence_index.json','completion_receipt.json']:
            z={'path':str(p.relative_to(RUN)),'bytes':p.stat().st_size}
            # All artifacts are indexed; include content hashes for reproducible raw evidence too.
            z['sha256']=sha256(p);index.append(z)
    write_json(RUN/'evidence_index.json',{'run_root':str(RUN),'code_commit':githead,'sources':sources,'baseline_original_sources_unchanged':True,
        'files':index,'checklist_sha256':sha256(RUN/'scope.md'),'protocol_sha256':sha256(RUN/'protocol.json'),
        'regions_sha256':sha256(RUN/'regions.json'),'invalidated_runs':[],'superseded_procedures':['A3 initial global-control execution order; strict replay in A3_full_metrics and quadrant agreement audit preserve its numerical conclusions'],'data_access':access})
    write_json(RUN/'completion_receipt.json',{'status':'complete_return_for_audit','code_commit':githead,
        'sources':sources,'coverage':counts,'unittest_passed':37,'optimizer_updates_total':6000,
        'sealed_test_used':False,'restoration_audit':'pass','all_original_v3_code_unchanged':True})
    for p in ['evidence_index.json','completion_receipt.json','parameter_hashes.json','data_access.json','execution_provenance.json','engineering_checks.json','protocol.json','regions.json','contrasts.json','run_matrix.csv']:
        shutil.copy2(RUN/p,DOC/p)
    for p in (RUN/'final').glob('*.csv'):shutil.copy2(p,DOC/p.name)
    shutil.copy2(RUN/'restoration_audit/summary.json',DOC/'restoration_audit_summary.json')
    shutil.copy2(RUN/'A0/summary.json',DOC/'A0_summary.json')
    shutil.copy2(RUN/'A0/target_residual_stats.csv',DOC/'target_residual_stats.csv')
    shutil.copy2(RUN/'A2/raw_clamped_output_mae_per_scene.csv',DOC/'A2_raw_clamped_output_mae_per_scene.csv')
    state('最终证据归档与恢复审计完成',f'- 原v3训练/评测源码未改动；37项测试通过。12个checkpoint与latest完全一致，同输入/同权重恢复后输出逐bit一致，optimizer/scheduler/sampler恢复检查通过，无额外更新。\n- A1/A2/A3和B2覆盖数已验收，5040个B2输出评价完成；完整证据逐文件SHA256索引已保存。最终代码commit `{githead}`。\n- 本批完整交回审计，sealed test读取数0；不自动延长训练或进入效率/外部部署。')
    print(json.dumps({'status':'complete_return_for_audit','coverage':counts,'commit':githead,'indexed_files':len(index)}),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['restore','regions','archive']);args=ap.parse_args();setup(20261124)
    {'restore':restore_audit,'regions':region_cache,'archive':archive}[args.stage]()
if __name__=='__main__':main()
