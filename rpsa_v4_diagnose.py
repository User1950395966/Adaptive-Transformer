"""A1-A3 full-image diagnostics; zero optimizer updates and explicit GT interventions."""
import argparse,csv,json,shutil,time
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from common import pad_input,write_json
from rpsa_common import load_rows
from rpsa_v3_common import setup,config,sobel,residual_target,image,map_metrics,topmask
from rpsa_v3_components import VALID
from rpsa_v3_adapter import windows
from rpsa_v4_model import make_model
from rpsa_v4_common import *


def load_old(c):
    saved=torch.load(VALID/c/'final.pth',map_location='cpu',weights_only=False)
    m=make_model(old_condition=c,state=saved['state']).cuda().eval().requires_grad_(False)
    m.adapter.collect=True
    return m


def cached(condition,row):
    return np.load(RUN/'A0/cache'/(condition+'_'+row['sample_id'].replace('/','_')+'.npz'))


def a1():
    if not json.loads((RUN/'A0/summary.json').read_text())['all_metrics_within_tolerance']:raise ValueError('A0 required')
    out=RUN/'A1';out.mkdir(exist_ok=False);(out/'maps').mkdir()
    reg=json.loads((RUN/'regions.json').read_text());thresholds=reg['thresholds'];mean=np.asarray(reg['rgb_mean_native_valid'],np.float32)[:,None,None]
    _,_,_,dev=load_rows();records=[];prior=[];keys=[]
    for condition in ['T1','T2','T3','T4','T5']:
      model=load_old(condition)
      with torch.inference_mode():
        for i,row in enumerate(dev):
            x=image(row,'input').cuda();xp,_=pad_input(x);raw=model(xp);aux=model.adapter.outputs
            # All predictions from input-only completed before obtaining GT.
            r2=aux['r2'][0].cpu().numpy();rh=aux['r_hat'][0,0].cpu().numpy();sh=aux['s_hat'][0,0].cpu().numpy()
            if condition in ['T1','T2']:
                cache=cached(condition,row)
                if digest(raw[0])!=digest(cache['raw']):raise ValueError('Legacy forward differs from cached strict-load output')
            y=image(row,'gt').cuda();h,w=y.shape[-2:];gt=gt_maps(x,y,r2.shape[-2:],thresholds)
            target=gt['rgb'][0].cpu().numpy();vf=gt['valid'][0,0].cpu().numpy()
            masks={'whole':vf,**{q:a[0,0].cpu().numpy() for q,a in gt['feature'].items()}}
            zero=np.zeros_like(r2);constant=np.broadcast_to(mean,r2.shape)
            base=torch.from_numpy(cached('T0',row)['raw'])[None].cuda()
            r0=F.interpolate(xp-base,size=r2.shape[-2:],mode='area')[0].cpu().numpy()
            rself=F.interpolate(xp-raw,size=r2.shape[-2:],mode='area')[0].cpu().numpy()
            r0c=F.interpolate(xp-base.clamp(0,1),size=r2.shape[-2:],mode='area')[0].cpu().numpy()
            rsc=F.interpolate(xp-raw.clamp(0,1),size=r2.shape[-2:],mode='area')[0].cpu().numpy()
            fields={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'condition':condition,'rain_version':row['sample_id'].split('/')[-1]}
            refs={'r2':r2,'zero':zero,'train_mean':constant,'R0_raw':r0,'Rself_raw':rself,'R0_clamped_reference':r0c,'Rself_clamped_reference':rsc}
            for name,p in refs.items():records.extend(residual_rows(p,target,masks,{**fields,'model':name}))
            fname=condition+'_'+row['sample_id'].replace('/','_')+'.npz'
            np.savez_compressed(out/'maps'/fname,r2=r2,r_hat=rh,s_hat=sh,valid=vf)
            for branch,p,t in [('rain_prior',rh,gt['r'][0,0].cpu().numpy()),('structure_prior',sh,gt['s'][0,0].cpu().numpy())]:
                stats,_=map_metrics(p[vf],t[vf])
                prior.append({**fields,'branch':branch,**stats})
            for branch in ['bg','rain']:
                ind=aux[branch+'_indices'];z={**fields,'branch':branch,**model.adapter.stats,
                   'K':64 if ind is None else 24,'indices_sha256':'dense64' if ind is None else digest(ind.to(torch.uint8))}
                for targetname,t in [('r_star',gt['r']),('s_star',gt['s'])]:
                    tok=windows(t,1).squeeze(-1).unsqueeze(-2).expand(1,-1,4,64,64)
                    z['selected_'+targetname]=float(tok.mean()) if ind is None else float(tok.gather(-1,ind).mean())
                keys.append(z)
            if (i+1)%30==0:
                print('A1',condition,i+1,flush=True)
                write_json(out/'progress.json',{'condition':condition,'images':i+1,'optimizer_updates':0})
      del model;torch.cuda.empty_cache()
    csv_union(out/'residual_per_image.csv',records)
    scenes=scene_rows(records,['condition','model','grid','quadrant','channel'],True)
    csv_union(out/'residual_per_scene.csv',scenes);csv_union(out/'prior_fidelity_per_image.csv',prior);csv_union(out/'key_per_image.csv',keys)
    # Paired differences retain the scene as independent sampling unit.
    lookup={(z['scene_id'],z['condition'],z['model'],z['quadrant'],z['channel']):z for z in scenes}
    summary={};contrasts=[]
    for c in ['T1','T2','T3','T4','T5']:
      summary[c]={}
      for q in ['whole']+QUADS:
        subset=[z for z in scenes if z['condition']==c and z['model']=='r2' and z['quadrant']==q and z['channel']=='RGB']
        z={'r2_mae':boot([a['mae'] for a in subset]),'r2_mse':boot([a['mse'] for a in subset]),'paired':{}}
        for ref in ['zero','train_mean','R0_raw']:
            diffs=[];imagebad=0
            for a in subset:
                b=lookup[(a['scene_id'],c,ref,q,'RGB')]
                if a['mae'] is not None and b['mae'] is not None:
                    d=a['mae']-b['mae'];diffs.append(d);contrasts.append({'scene_id':a['scene_id'],'condition':c,'quadrant':q,'reference':ref,'delta_mae':d,'delta_mse':a['mse']-b['mse']})
            im={(a['sample_id'],a['model']):a for a in records if a['condition']==c and a['quadrant']==q and a['channel']=='RGB'}
            for sid in {a[0] for a in im}:
                aa=im[(sid,'r2')]['mae'];bb=im[(sid,ref)]['mae']
                if aa is not None and bb is not None:imagebad+=aa>bb
            z['paired'][ref]={**boot(diffs),'worse_images':imagebad,'worse_scenes':int(sum(d>0 for d in diffs))}
        summary[c][q]=z
    csv_union(out/'paired_scene_contrasts.csv',contrasts)
    write_json(out/'summary.json',{'status':'complete','images':180,'conditions':5,'native_half_only':True,'results':summary,
       'optimizer_updates':0,'sealed_test_used':False,'constant_top20':'NA when prediction magnitude is constant; not localization evidence',
       'scene_residual_weight':'valid-cell weighted within six rain versions, then valid-scene mean'})
    shutil.copy2(out/'summary.json',DOC/'A1_summary.json')
    t=summary['T2'];state('A1 全量RGB残差诊断完成',f"- 旧有效T1–T5在180对完整图上完成有符号RGB r2、零/训练均值/R0/Rself参照和互斥四象限评估，原生半分辨率仅纳入完全有效单元；浮点r2/r_hat/s_hat已缓存。\n- T2全图r2 MAE scene mean={t['whole']['r2_mae']['mean']:.8f}；相对零残差差={t['whole']['paired']['zero']['mean']:+.8f}，相对R0差={t['whole']['paired']['R0_raw']['mean']:+.8f}。完整分象限及逐通道NA/计数保存在A1。\n- 本阶段无优化器更新，不将辅助头表现等同于r_hat定位表现；依清单继续A2。")


def a2():
    out=RUN/'A2';out.mkdir(exist_ok=False);(out/'raw_outputs').mkdir()
    _,_,_,dev=load_rows();thresholds=json.loads((RUN/'regions.json').read_text())['thresholds']
    expected={(r['sample_id'],r['condition']):r for r in csv.DictReader((VALID/'endpoint/per_image.csv').open())}
    records=[];whole=[];hashes=[]
    names=['T0','T1','T2','T3','T4','T5','T6_oracle','T2_shuffle','T2_constant','T2_no_bg','T2_no_rain']
    # Per-condition serial execution; exact hashes permit reuse of locked whole-image metrics.
    for name in names:
      cached_name=name in ['T0','T1','T2'];c=name if name in ['T1','T2','T3','T4','T5'] else 'T2'
      model=None if cached_name else load_old(c)
      with torch.inference_mode():
        for i,row in enumerate(dev):
            x=image(row,'input').cuda();xp,_=pad_input(x)
            if cached_name:raw=cached(name,row)['raw']
            elif name=='T6_oracle':
                y=image(row,'gt').cuda();yp,_=pad_input(y)
                r,_=residual_target(xp,yp,config()['targets']);s=(sobel(yp)/model.tau_s).clamp(0,1)
                model.adapter.oracle=(r,s);model.adapter.mode='oracle';raw=model(xp)[0].cpu().numpy()
            else:
                model.adapter.mode=name.replace('T2_','') if name.startswith('T2_') else 'normal'
                raw=model(xp)[0].cpu().numpy()
            if not cached_name:np.savez_compressed(out/'raw_outputs'/(name+'_'+row['sample_id'].replace('/','_')+'.npz'),raw=raw)
            y=image(row,'gt').cuda();h,w=y.shape[-2:];target=y[0].cpu().numpy()
            gt=gt_maps(x,y,(xp.shape[-2]//2,xp.shape[-1]//2),thresholds)
            masks={q:a[0,0].cpu().numpy() for q,a in gt['full'].items()}
            rgb=raw[:,:h,:w].clip(0,1);base=cached('T0',row)['raw'][:,:h,:w].clip(0,1)
            t1=cached('T1',row)['raw'][:,:h,:w].clip(0,1);normal=cached('T2',row)['raw'][:,:h,:w].clip(0,1)
            fields={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'condition':name,'gt_diagnostic':name=='T6_oracle'}
            qrows=quadrant_rows(rgb,target,base,t1,normal,masks,fields);records.extend(qrows)
            ref=expected[(row['sample_id'],name)];same=digest(rgb.transpose(1,2,0).copy())==ref['output_sha256']
            if not same:raise ValueError('A2 cannot reuse old metrics: output hash changed '+name+' '+row['sample_id'])
            hashes.append({**fields,'raw_sha256':digest(raw),'old_clamped_hash_matches':same})
            whole.append({**fields,**{k:float(ref[k]) for k in ['lpips','mse','psnr','ssim']}})
            if abs(sum(z['contribution'] for z in qrows)-float(ref['mse']))>1e-12:raise ValueError('Contribution sum mismatch')
            if max(z['identity_error'] for z in qrows)>1e-12:raise ValueError('Error decomposition mismatch')
            if (i+1)%45==0:print('A2',name,i+1,flush=True)
      del model;torch.cuda.empty_cache()
    csv_union(out/'quadrants_per_image.csv',records)
    scenes=scene_rows(records,['condition','quadrant'],True);csv_union(out/'quadrants_per_scene.csv',scenes)
    csv_union(out/'contributions.csv',[{k:r[k] for k in ['sample_id','scene_id','condition','quadrant','valid_count','fraction','contribution','delta_T0_contribution','delta_T1_contribution','delta_T2_contribution']} for r in records])
    csv_union(out/'error_decomposition.csv',[{k:r[k] for k in ['sample_id','scene_id','condition','quadrant','cross_term','energy','cross_contribution','energy_contribution','delta_T0_mse','identity_error']} for r in records])
    csv_union(out/'whole_per_image.csv',whole);csv_union(out/'output_hashes.csv',hashes)
    summary={}
    for c in names:
        summary[c]={q:{k:boot([z[k] for z in scenes if z['condition']==c and z['quadrant']==q and z[k] is not None]) for k in ['fraction','contribution','mse','delta_T0_contribution','delta_T1_contribution','cross_contribution','energy_contribution']} for q in QUADS}
    write_json(out/'summary.json',{'status':'complete','results':summary,'images':180,'conditions':11,
        'all_locked_output_hashes_match':True,'max_identity_error':max(z['identity_error'] for z in records),
        'optimizer_updates':0,'sealed_test_used':False,'whole_metrics_reused':'only after per-image clamped FP32 SHA256 match'})
    shutil.copy2(out/'summary.json',DOC/'A2_summary.json')
    state('A2 互斥四象限贡献诊断完成','- 11条件×180完整dev图已完成四象限SSE/计数/条件MSE/整图贡献/方向分解；每张图贡献之和均精确重构旧整图MSE，分解恒等误差≤1e-12。\n- 所有1980张clamp浮点输出hash与旧评估一致，故复用对应锁定全图LPIPS/PSNR/SSIM/MSE；没有使用PNG近似。\n- 零优化器更新，完整展示RH_SH/RH_SL/RL_SH/RL_SL，继续A3固定Key写入干预。')


def a3():
    out=RUN/'A3';out.mkdir(exist_ok=False)
    _,_,_,dev=load_rows();thresholds=json.loads((RUN/'regions.json').read_text())['thresholds']
    model=load_old('T2');metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    names=['normal','all_off','no_bg','no_rain','no_x','only_x']+['gt_off_'+b+'_'+q for q in QUADS for b in ['bg','rain']]
    records=[];whole=[];inv=[];effects=[]
    with torch.inference_mode():
      for i,row in enumerate(dev):
        x=image(row,'input').cuda();xp,_=pad_input(x);model.adapter.reuse_reads=False;model.adapter.write_mode='normal';normal=model(xp)
        cache=model.adapter.read_cache
        hashes={k:digest(v) if v is not None else None for k,v in cache.items() if k in ['x','rh','uh','sh','ob','orr','ib','ir']}
        # GT is acquired only after the input-only reference read cache exists.
        y=image(row,'gt').cuda();h,w=y.shape[-2:];target=y[0].cpu().numpy()
        gt=gt_maps(x,y,model.adapter.outputs['r2'].shape[-2:],thresholds);model.adapter.gt_masks=gt['feature']
        masks={q:a[0,0].cpu().numpy() for q,a in gt['full'].items()}
        base=cached('T0',row)['raw'][:,:h,:w].clip(0,1);t1=cached('T1',row)['raw'][:,:h,:w].clip(0,1)
        norm=normal[0,:,:h,:w].cpu().numpy().clip(0,1)
        for mode in names:
            if mode=='normal':raw=normal
            else:model.adapter.reuse_reads=True;model.adapter.write_mode=mode;raw=model(xp)
            unchanged=all((digest(cache[k]) if cache[k] is not None else None)==v for k,v in hashes.items())
            if not unchanged:raise ValueError('Read cache mutated by query intervention')
            rgb=raw[0,:,:h,:w].cpu().numpy().clip(0,1)
            fields={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'condition':mode,'gt_diagnostic':mode.startswith('gt_off_')}
            records.extend(quadrant_rows(rgb,target,base,t1,norm,masks,fields))
            mse=float(((rgb.astype(np.float64)-target.astype(np.float64))**2).mean())
            whole.append({**fields,'mse':mse,'psnr':-10*np.log10(mse),'lpips':float(metric(raw[...,:h,:w].clamp(0,1),y,normalize=True)),
                'raw_mae_to_normal':float((raw-normal).abs().mean())})
            inv.append({**fields,'key_prior_aggregates_identical':unchanged,'read_hashes':hashes})
            if mode=='all_off' and float(np.max(abs(rgb-base)))>1e-6:raise ValueError('All writes off did not restore T0')
        o=model.adapter.outputs
        for j,b in enumerate(['bg','rain','x']):effects.append({'sample_id':row['sample_id'],'scene_id':row['scene_id'],'branch':b,'write_rms':float(o['pieces'][j].square().mean().sqrt())})
        model.adapter.reuse_reads=False;model.adapter.write_mode='normal';model.adapter.gt_masks=None
        if (i+1)%15==0:
            csv_union(out/'write_interventions.csv',records);csv_union(out/'whole_per_image.csv',whole)
            print('A3',i+1,'/180',flush=True)
    scenes=scene_rows(records,['condition','quadrant'],True)
    csv_union(out/'write_interventions.csv',records);csv_union(out/'per_scene.csv',scenes);csv_union(out/'whole_per_image.csv',whole);csv_union(out/'write_rms.csv',effects)
    write_json(out/'key_invariance.json',{'checks':inv,'all_pass':True,'method':'same input/query features exactly verified; cached original keys, priors and O_bg/O_rain reused unchanged','optimizer_updates':0})
    summary={c:{q:{k:boot([z[k] for z in scenes if z['condition']==c and z['quadrant']==q and z[k] is not None]) for k in ['mse','delta_T2_mse','delta_T2_contribution','output_mae_to_T2']} for q in QUADS} for c in names}
    write_json(out/'summary.json',{'status':'complete','results':summary,'images':180,'conditions':14,'all_key_invariance':True,'optimizer_updates':0,'sealed_test_used':False})
    shutil.copy2(out/'summary.json',DOC/'A3_summary.json')
    state('A3 固定Key的Query写入干预完成','- 旧T2终点14条件×180完整dev图，包含8种GT象限局部分支关闭；normal/all_off/no_bg/no_rain/no_x/only_x与局部干预均记录四象限传播。\n- 每次干预逐元素检查该层输入相同，并复用未修改的Key/prior/O_bg/O_rain；所有检查通过，全新增写入关闭恢复T0。GT干预显式标记、仅用于诊断。\n- A0–A3均零优化器更新，依授权继续B0–B2固定矩阵，不按A阶段结果选条件。')



def a3_metrics():
    """Complete locked whole-image metrics and raw caches for the same A3 instruments."""
    import concurrent.futures,multiprocessing
    from metrics import evaluate
    out=RUN/'A3_full_metrics';out.mkdir(exist_ok=False);(out/'raw_outputs').mkdir()
    _,_,_,dev=load_rows();thresholds=json.loads((RUN/'regions.json').read_text())['thresholds']
    model=load_old('T2');metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    old={(z['sample_id'],z['condition']):z for z in csv.DictReader((RUN/'A3/whole_per_image.csv').open())}
    names=['normal','all_off','no_bg','no_rain','no_x','only_x']+['gt_off_'+b+'_'+q for q in QUADS for b in ['bg','rain']]
    rows=[];tasks=[]
    def collect():
        task,fields,ref=tasks.pop(0);fields.update(task.result())
        assert abs(fields['mse']-float(ref['mse']))<1e-12
        assert abs(fields['lpips']-float(ref['lpips']))<1e-7
        assert abs(fields['raw_mae_to_normal_padded']-float(ref['raw_mae_to_normal']))<1e-8
        fields['first_A3_metrics_reproduced']=True;rows.append(fields)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
      with torch.inference_mode():
       for i,row in enumerate(dev):
        sid=row['sample_id'].replace('/','_');x=image(row,'input').cuda();xp,_=pad_input(x)
        model.adapter.reuse_reads=False;model.adapter.write_mode='normal';normal=model(xp)
        outputs={'normal':normal}
        for mode in names[1:6]:
            model.adapter.reuse_reads=True;model.adapter.write_mode=mode;outputs[mode]=model(xp)
        # All six input-only controls are complete before GT is opened.
        y=image(row,'gt').cuda();h,w=y.shape[-2:];gt=gt_maps(x,y,model.adapter.outputs['r2'].shape[-2:],thresholds)
        model.adapter.gt_masks=gt['feature'];target=y[0].permute(1,2,0).cpu().numpy()
        for mode in names[6:]:
            model.adapter.reuse_reads=True;model.adapter.write_mode=mode;outputs[mode]=model(xp)
        for mode in names:
            raw=outputs[mode]
            np.savez_compressed(out/'raw_outputs'/(mode+'_'+sid+'.npz'),raw=raw[0].cpu().numpy())
            clamped=raw[...,:h,:w].clamp(0,1);rgb=clamped[0].permute(1,2,0).cpu().numpy()
            fields={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'condition':mode,'gt_diagnostic':mode.startswith('gt_off_'),
                'lpips':float(metric(clamped,y,normalize=True)),'raw_mae_to_normal_padded':float((raw-normal).abs().mean()),
                'raw_mae_to_normal_cropped':float((raw[...,:h,:w]-normal[...,:h,:w]).abs().mean()),
                'output_sha256':digest(rgb),'raw_output_sha256':digest(raw)}
            tasks.append((pool.submit(evaluate,rgb,target,'project_rgb_float'),fields,old[(row['sample_id'],mode)]))
            while len(tasks)>=20:collect()
        model.adapter.reuse_reads=False;model.adapter.write_mode='normal';model.adapter.gt_masks=None
        if (i+1)%30==0:print('A3 full metrics',i+1,flush=True)
      while tasks:collect()
    csv_union(out/'whole_per_image.csv',rows);csv_union(out/'whole_per_scene.csv',scene_rows(rows,['condition']))
    write_json(out/'summary.json',{'status':'complete','outputs':2520,'all_first_A3_metrics_reproduced':True,'full_metrics':['mse','psnr','ssim','lpips'],
        'raw_FP32_cached':True,'all_input_only_controls_completed_before_GT_read':True,'optimizer_updates':0,'sealed_test_used':False,
        'purpose':'SSIM and complete float-cache supplement; same weights/conditions/masks, no new contrast or selection'})
    shutil.copy2(out/'summary.json',DOC/'A3_full_metrics_summary.json')
    state('A3 全图指标与浮点缓存补齐','- 对相同14条件×180图补齐原锁定RGB SSIM及完整raw FP32缓存；MSE/LPIPS/原始输出MAE均重现首次A3记录。原A3目录保留，补充证据独立存于A3_full_metrics。\n- 本次为相同条件的零更新完整性复核，没有新增研究条件或训练更新。')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['A1','A2','A3','A3_metrics']);args=ap.parse_args();setup(20261124)
    {'A1':a1,'A2':a2,'A3':a3,'A3_metrics':a3_metrics}[args.stage]()
if __name__=='__main__':main()
