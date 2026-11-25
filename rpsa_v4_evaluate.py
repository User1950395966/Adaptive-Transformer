"""B2 fixed endpoints, full images, independent Query controls and scene summaries."""
import argparse,concurrent.futures,csv,json,multiprocessing,shutil,subprocess,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from common import pad_input,sha256,write_json
from rpsa_common import load_rows
from rpsa_v3_common import setup,image,map_metrics,topmask
from rpsa_v3_adapter import windows,module_hash
from rpsa_v3_select import overlap
from rpsa_v4_model import make_model
from rpsa_v4_common import *
from metrics import evaluate

CONTROL_MODES=['ones','mean','shift_g','shift_prior_inputs','rms','no_bg','no_rain','no_x']


def worker(rgb,target,base,old_t1,normal,full_masks,fields,r2=None,rgb_target=None,feature_masks=None,selfres=None,selfclamp=None,reference_rows=None):
    metrics=evaluate(rgb.transpose(1,2,0).copy(),target.transpose(1,2,0).copy(),'project_rgb_float')
    qs=quadrant_rows(rgb,target,base,old_t1,normal,full_masks,fields)
    if abs(sum(z['contribution'] for z in qs)-metrics['mse'])>1e-12:raise ValueError('B2 contribution identity')
    if max(z['identity_error'] for z in qs)>1e-12:raise ValueError('B2 direction identity')
    rs=[]
    if r2 is not None:
        for name,p in [('r2',r2),('Rself_raw',selfres),('Rself_clamped_reference',selfclamp)]:
            rs.extend(residual_rows(p,rgb_target,feature_masks,{**fields,'model':name}))
        for r in reference_rows:
            z={**r,**fields}
            rs.append(z)
    return {**fields,**metrics},qs,rs


def cpu(t):return t.detach().cpu().numpy()


def reference_rows():
    # A1's input-only/GT references are identical across all B conditions and seeds.
    by={}
    for z in csv.DictReader((RUN/'A1/residual_per_image.csv').open()):
        if z['condition']!='T2' or z['model'] not in ('zero','train_mean','R0_raw','R0_clamped_reference'):continue
        for k,v in list(z.items()):
            if k not in ('sample_id','scene_id','condition','rain_version','model','grid','quadrant','channel','na_reason'):
                z[k]=float(v) if v else None
        by.setdefault(z['sample_id'],[]).append(z)
    return by


def gate_stats(aux,gt,fields):
    rows=[]
    for j,br in enumerate(['bg','rain','x']):
        g=aux['g'][:,j:j+1];raw=aux['raw_g'][:,j:j+1];d=aux['pieces'][j]
        energy=float(d.square().mean());coeff=float(g.mean())
        rows.append({**fields,'branch':br,'quadrant':'whole',
            'gate_mean':coeff,'gate_min':float(g.min()),'gate_max':float(g.max()),
            'gate_spatial_variance':float(g.var((-2,-1),unbiased=False).mean()),
            'raw_gate_spatial_variance':float(raw.var((-2,-1),unbiased=False).mean()),
            'ungated_energy':energy,'gated_energy':float((g*d).square().mean()),
            'write_rms':float((g*d).square().mean().sqrt()),'zero_energy_branch':energy==0,
            'valid_count':int(gt['valid'].sum())})
        for q,mask in gt['feature'].items():
            n=int(mask.sum());z=g[mask]
            rows.append({**fields,'branch':br,'quadrant':q,'gate_mean':float(z.mean()) if n else None,
                'gate_min':float(z.min()) if n else None,'gate_max':float(z.max()) if n else None,
                'gate_spatial_variance':float(z.var(unbiased=False)) if n else None,
                'raw_gate_spatial_variance':None,'ungated_energy':None,'gated_energy':None,'write_rms':None,
                'zero_energy_branch':None,'valid_count':n})
    return rows


def key_stats(aux,gt,fields,reference):
    rows=[];vf=gt['valid'][0,0].cpu().numpy()
    for branch in ['bg','rain']:
        inds=aux[branch+'_indices'];targetname='s' if branch=='bg' else 'r'
        z={**fields,'branch':branch,'K':64 if inds is None else 24,
           'indices_sha256':'dense64' if inds is None else digest(inds.to(torch.uint8))}
        if inds is not None:
            other=torch.from_numpy(reference[branch]).to(inds.device).long()
            z['overlap_to_C11']=overlap(inds[0],other[0])[0]
        else:z['overlap_to_C11']=24/64
        for name in ['r','s']:
            t=gt[name]
            mask=torch.zeros_like(t);a=t[0,0].cpu().numpy()
            chosen=topmask(a[vf]);flat=np.zeros(a.shape,bool);flat[vf]=chosen
            mask[0,0]=torch.from_numpy(flat).to(t.device)
            tok=windows(mask,1).squeeze(-1).unsqueeze(-2).expand(1,-1,4,64,64)
            tv=windows(t,1).squeeze(-1).unsqueeze(-2).expand_as(tok)
            z['selected_'+name+'_mean']=float(tv.mean()) if inds is None else float(tv.gather(-1,inds).mean())
            z['selected_'+name+'_top20']=float(tok.mean()) if inds is None else float(tok.gather(-1,inds).mean())
            # Analytic expected control: four fixed anchors plus 20 without replacement from remaining 60.
            anchors=tok[..., [0,7,56,63]].sum(-1)
            expected=(anchors+(tok.sum(-1)-anchors)*(20/60))/24
            z['random_expected_'+name+'_top20']=float(expected.mean()) if inds is not None else float(tok.mean())
        rows.append(z)
    return rows


def run_condition(seed,condition,pool,refs,dev):
    out=RUN/'B2'/str(seed)/condition;out.mkdir(parents=True,exist_ok=True)
    if (out/'summary.json').exists():print('skip evaluated',seed,condition,flush=True);return
    (out/'maps').mkdir(exist_ok=True)
    ckpath=RUN/'B1'/str(seed)/condition/'final.pth';ck=torch.load(ckpath,map_location='cpu',weights_only=False)
    model=make_model(condition,seed).cuda().eval().requires_grad_(False);model.load_state_dict(ck['state'],strict=True)
    assert module_hash(model.new_items())==ck['new_final_hash']
    model.adapter.collect=True
    metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    thresholds=json.loads((RUN/'regions.json').read_text())['thresholds']
    whole=[];regions=[];residual=[];gates=[];priors=[];keys=[];inv=[];tasks=[];hashes=[]
    def collect_one():
        task,lp,more=tasks.pop(0);w,q,r=task.result();w.update(lp);whole.append(w);regions.extend(q);residual.extend(r)
    with torch.inference_mode():
      for i,row in enumerate(dev):
        sid=row['sample_id'].replace('/','_');x=image(row,'input').cuda();xp,_=pad_input(x)
        model.adapter.reuse_reads=False;model.adapter.write_mode='normal';normal_raw=model(xp)
        normal_aux=dict(model.adapter.outputs);normal_stats=dict(model.adapter.stats)
        outputs={'normal':normal_raw};auxs={'normal':normal_aux}
        reference=RUN/'B2'/str(seed)/'C11/maps'/(sid+'.npz')
        if condition=='C11':
            keyref={br:cpu(normal_aux[br+'_indices']).astype(np.uint8) for br in ['bg','rain']}
        else:
            with np.load(reference) as ref:keyref={br:ref['key_'+br] for br in ['bg','rain']}
        if condition=='C11':
            for mode in CONTROL_MODES:
                model.adapter.reuse_reads=True;model.adapter.write_mode=mode;outputs[mode]=model(xp);auxs[mode]=dict(model.adapter.outputs)
                for key in ['r_hat','u_hat','s_hat','bg','rain','bg_indices','rain_indices']:
                    if not torch.equal(normal_aux[key],auxs[mode][key]):raise ValueError('Query intervention modified reads '+key)
                inv.append({'sample_id':row['sample_id'],'condition':mode,'same_layer_input_key_prior_aggregate':True,
                    'bg_key_sha256':digest(normal_aux['bg_indices'].to(torch.uint8)),
                    'rain_key_sha256':digest(normal_aux['rain_indices'].to(torch.uint8))})
        # Only now is GT read; every deployable intervention above is input-only.
        y=image(row,'gt').cuda();h,w=y.shape[-2:];target=cpu(y[0]);shape=normal_aux['r2'].shape[-2:]
        gt=gt_maps(x,y,shape,thresholds)
        masks={q:cpu(z[0,0]) for q,z in gt['full'].items()};fmasks={'whole':cpu(gt['valid'][0,0]),**{q:cpu(z[0,0]) for q,z in gt['feature'].items()}}
        basefile=np.load(RUN/'A0/cache'/('T0_'+sid+'.npz'));base=basefile['raw'][:,:h,:w].clip(0,1)
        t1file=np.load(RUN/'A0/cache'/('T1_'+sid+'.npz'));old_t1=t1file['raw'][:,:h,:w].clip(0,1)
        normal=cpu(normal_raw[0,:,:h,:w]).clip(0,1)
        saved={'raw':cpu(normal_raw[0]),'r2':cpu(normal_aux['r2'][0]),'r_hat':cpu(normal_aux['r_hat'][0]),
               's_hat':cpu(normal_aux['s_hat'][0]),'g':cpu(normal_aux['g'][0]),'raw_g':cpu(normal_aux['raw_g'][0])}
        if condition=='C11':saved.update({'key_'+br:keyref[br] for br in ['bg','rain']})
        np.savez_compressed(out/'maps'/(sid+'.npz'),**saved)
        fields={'sample_id':row['sample_id'],'scene_id':row['scene_id'],'seed':seed,'condition':condition,'write_mode':'normal'}
        for name in ['r','s']:
            pred=cpu(normal_aux['r_hat' if name=='r' else 's_hat'][0,0]);truth=cpu(gt[name][0,0]);valid=fmasks['whole']
            p,_=map_metrics(pred[valid],truth[valid]);priors.append({**fields,'prior':name,**p})
        keys.extend(key_stats(normal_aux,gt,{**fields,**normal_stats},keyref))
        for mode,raw in outputs.items():
            f={**fields,'write_mode':mode};aux=auxs[mode];gates.extend(gate_stats(aux,gt,f))
            cropped=raw[...,:h,:w].clamp(0,1);rgb=cpu(cropped[0])
            lpf={'lpips':float(metric(cropped,y,normalize=True)),
                 'raw_output_mae_to_normal':float((raw[...,:h,:w]-normal_raw[...,:h,:w]).abs().mean()),
                 'output_sha256':digest(rgb),'raw_output_sha256':digest(raw)}
            if mode=='normal':
                selfres=cpu(F.interpolate(xp-raw,size=shape,mode='area')[0])
                selfclamp=cpu(F.interpolate(xp-raw.clamp(0,1),size=shape,mode='area')[0])
                args=(cpu(aux['r2'][0]),cpu(gt['rgb'][0]),fmasks,selfres,selfclamp,refs[row['sample_id']])
            else:args=(None,None,None,None,None,None)
            tasks.append((pool.submit(worker,rgb,target,base,old_t1,normal,masks,f,*args),lpf,None))
            hashes.append({**f,**lpf})
            while len(tasks)>=20:collect_one()
        model.adapter.reuse_reads=False;model.adapter.write_mode='normal'
        if (i+1)%15==0:
            write_json(RUN/'B2/progress.json',{'seed':seed,'condition':condition,'images':i+1,'total':180,'optimizer_updates':0})
            print('B2',seed,condition,i+1,flush=True)
    while tasks:collect_one()
    csv_union(out/'whole_per_image.csv',whole);ws=scene_rows(whole,['condition','seed','write_mode']);csv_union(out/'whole_per_scene.csv',ws)
    csv_union(out/'quadrants_per_image.csv',regions);qs=scene_rows(regions,['condition','seed','write_mode','quadrant'],True);csv_union(out/'quadrants_per_scene.csv',qs)
    csv_union(out/'contributions.csv',[{k:r[k] for k in ['sample_id','scene_id','seed','condition','write_mode','quadrant','valid_count','fraction','contribution','delta_T0_contribution','cross_contribution','energy_contribution']} for r in regions])
    csv_union(out/'error_decomposition.csv',[{k:r[k] for k in ['sample_id','scene_id','seed','condition','write_mode','quadrant','cross_term','energy','cross_contribution','energy_contribution','delta_T0_mse','identity_error']} for r in regions])
    csv_union(out/'residual_per_image.csv',residual);rs=scene_rows(residual,['condition','seed','write_mode','model','grid','quadrant','channel'],True);csv_union(out/'residual_per_scene.csv',rs)
    csv_union(out/'gates_per_image.csv',gates);csv_union(out/'priors_per_image.csv',priors);csv_union(out/'keys_per_image.csv',keys);csv_union(out/'output_hashes.csv',hashes)
    write_json(out/'key_invariance.json',{'all_pass':True,'checks':inv,'fixed_weight_writes_only':True})
    for c,sc in [('gates',gates),('priors',priors),('keys',keys)]:
        grouping={'gates':['condition','seed','write_mode','branch','quadrant'],'priors':['condition','seed','write_mode','prior'],'keys':['condition','seed','write_mode','branch']}[c]
        csv_union(out/(c+'_per_scene.csv'),scene_rows(sc,grouping))
    summary={'status':'complete','seed':seed,'condition':condition,'images':180,'write_modes':list(outputs),
        'whole':{mode:{k:boot([z[k] for z in ws if z['write_mode']==mode]) for k in ['mse','psnr','ssim','lpips','raw_output_mae_to_normal']} for mode in outputs},
        'max_decomposition_identity_error':max(z['identity_error'] for z in regions),'all_key_invariance':True,
        'parameter_hash_before':ck['new_final_hash'],'parameter_hash_after':module_hash(model.new_items()),
        'checkpoint_sha256':sha256(ckpath),'regions_sha256':sha256(RUN/'regions.json'),'sealed_test_used':False,
        'field_mapping':'delta_T1 uses fixed OLD T1; delta_T2 uses same-condition normal for interventions; new matched contrasts derived by scene SSE in finalization',
        'residual_na':'empty/constant handled explicitly; references zero/mean/R0 reused exactly from A1 T2 inputs/GT'}
    assert summary['parameter_hash_before']==summary['parameter_hash_after']
    write_json(out/'summary.json',summary)
    del model,metric;torch.cuda.empty_cache()
    state(f'B2 seed {seed} / {condition} 全图终点评价完成',f"- 180对完整dev图，{len(outputs)}种固定同权重Query条件，四象限误差贡献/方向分解、r2误差、先验fidelity、key统计和门分布已保存。\n- 评估前后参数hash一致；固定写入控制不改变本层Key/prior/O_bg/O_rain，输入-only预测先于GT评分。无优化器更新。")


def main():
    setup(20261124)
    if not (RUN/'B1/summary.json').exists():raise ValueError('Complete fixed training batch first')
    _,_,_,dev=load_rows();refs=reference_rows()
    with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
        for seed in SEEDS:
            for c in ['C11','C00','C10','C01','CM1','CD1']:run_condition(seed,c,pool,refs,dev)
    write_json(RUN/'B2/endpoints_complete.json',{'status':'complete','normal_conditions':12,'images_each':180,
       'extra_C11_controls_each_seed':8,'evaluated_outputs':5040,'optimizer_updates':0,'sealed_test_used':False})
if __name__=='__main__':
    try:main()
    except BaseException:write_json(RUN/'B2_failure.json',{'traceback':traceback.format_exc(),'sealed_test_used':False});raise
