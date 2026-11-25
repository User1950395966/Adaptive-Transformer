"""Predeclare finite v4 batch, train-only regions, and old-model reproduction."""
import argparse, concurrent.futures, csv, json, random, shutil, subprocess, time
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from common import ROOT, build_model, load_checkpoint, pad_input, sha256, write_json
from rpsa_common import load_rows, sample_batch
from rpsa_v3_common import CHECKPOINT, setup, image, config, sobel, residual_target, receipt
from rpsa_v3_components import VALID
from rpsa_v4_common import *
from rpsa_v4_model import make_model, cycle_loss
from rpsa_v3_adapter import RPSAv3, module_hash
from metrics import evaluate


def initialize():
    RUN.mkdir(exist_ok=False);(RUN/'A0').mkdir();DOC.mkdir(parents=True,exist_ok=True)
    checklist=Path('/root/autodl-fs/adaptive_transformer/revision/执行模型修正清单_RPSA_v4_Query写入与四象限_20261124.md')
    shutil.copy2(checklist,RUN/'scope.md')
    protocol={'status':'locked_before_new_evaluation','old_reference_commit':'242b1963b777f0dc310b0ca14d5d98d0deffe78d',
        'checklist_sha256':sha256(checklist),'allowed_stages':['A0','A1','A2','A3','B0','B1','B2'],
        'updates_max':6000,'seeds':SEEDS,'conditions':CONDITIONS,'updates_each':500,'batch':8,'patch':128,
        'optimizer':{'type':'AdamW','lr':1e-4,'weight_decay':1e-4,'betas':[.9,.999]},'clip':.01,
        'scheduler':{'type':'CosineAnnealingLR','T_max':3000,'eta_min':0},
        'loss_weights':{'clean':1,'rain':.5,'unc':.1,'cycle':.2,'edge':.05,'lpips':.02},
        'query_head':{'in':98,'hidden':16,'out':3,'bias_both':True,'last_zero':True,'parameters':1635,'gate':'1+0.5*tanh(z)',
                      'input':'stopgrad(normalized attention x,r_hat,s_hat)','rng':'CPU fork seed+1000003'},
        'frozen':'entire AST-v2 incl QKV','layer':'decoder_level2.0.attn','window':8,'K':24,'heads':4,
        'seed_interpretation':'independent new-module/data repeats, same pretrained backbone',
        'metric_tolerances':{'lpips':1e-7,'psnr':1e-5,'ssim':1e-7,'mse':1e-9,'gate_identity_max_abs':1e-6},
        'quality':{'lpips_vs_T0_relative_max':-.005,'lpips_vs_CD1_relative_max':-.0025,
                   'psnr_delta_min':-.05,'ssim_delta_min':-.0005,'mse_relative_max':.01},
        'precision':'FP32','TF32':False,'test_access':False,'after_B2':'stop and return audit',
        'prohibited':['old V5','long training','efficiency','sealed test','additional hyperparameter search'],
        'software':receipt('v4_protocol',20261124)}
    write_json(RUN/'protocol.json',protocol)
    contrasts={'bootstrap_seed':20261124,'resamples':10000,'unit':'30 clean scenes; six rain versions pooled within scene',
        'seed_pooling':'average seeds within same scene first, resample 30 scenes',
        'primary_query':'C11-CM1 RH_SH contribution','cycle':{'C10':.5,'C00':-.5,'C11':.5,'C01':-.5},
        'interaction':{'C11':1,'C10':-1,'C01':-1,'C00':1},'sparse':'C11-CD1',
        'interpretation':'exploratory pointwise intervals; no confirmatory significance or equivalence claim',
        'regional_mse':'within scene sum SSE/(3*sum N), then unweighted valid-scene mean',
        'contribution':'per image SSE/(3*H*W), average six versions then scenes',
        'NA':'empty region conditional MSE is NA, contribution zero; constant correlation NA'}
    write_json(RUN/'contrasts.json',contrasts)
    schedule=[]
    for seed in SEEDS:
        order=CONDITIONS.copy();random.Random(seed+71).shuffle(order)
        for i,c in enumerate(order):schedule.append({'seed':seed,'order':i+1,'condition':c,'updates':500,
            'cycle_cut':c in ('C10','C11','CM1','CD1'),'query':c not in ('C00','C10'),'dense':c=='CD1'})
    csv_write(RUN/'run_matrix.csv',schedule)
    write_json(RUN/'regions.json',{'status':'pending_train_only_exact_p80','high':'> threshold','ties':'low',
         'native_target':'r=clip(mean(abs(I-Y))/tau_r), s=clip(Sobel_per_channel(Y)/tau_s)',
         'feature':'area(reflect_pad(native target)) at actual r2 half grid; include area(zero_pad(valid))==1 only',
         'quantile':'numpy quantile q=.8 method=linear, all train pixels pooled; six versions weighted per pair'})
    for name in ['protocol.json','contrasts.json','run_matrix.csv','regions.json','scope.md']:shutil.copy2(RUN/name,DOC/name)
    state('A0 协议锁定开始','- 新批次目录已创建，旧v3证据不变。固定6条件×2seed×500更新，总上限6000；先完成A0工程验收与A1–A3零更新全量诊断。\n- 主要Query比较固定为C11−CM1的RH_SH整图误差贡献；30-scene配对bootstrap，seed20261124，10000次；不使用sealed test。')


def thresholds():
    _,_,train,_=load_rows();pool=[[],[],[],[]];means=[];total=0
    tau_s=float(json.loads((ROOT/'runs/rpsa_v3_20261120/V2/thresholds.json').read_text())['tau_s'])
    with torch.inference_mode():
        for i,row in enumerate(train):
            x=image(row,'input').cuda();y=image(row,'gt').cuda();h,w=y.shape[-2:]
            xp,_=pad_input(x);shape=(xp.shape[-2]//2,xp.shape[-1]//2)
            r,_=residual_target(x,y,config()['targets']);s=(sobel(y)/tau_s).clamp(0,1)
            rp,_=pad_input(r);sp,_=pad_input(s)
            v=valid_grid(h,w,xp.shape[-2:],shape)
            rf=F.interpolate(rp,size=shape,mode='area');sf=F.interpolate(sp,size=shape,mode='area')
            for group,a in zip(pool,[r.flatten(),s.flatten(),rf[v],sf[v]]):group.append(a.cpu().numpy())
            yp,_=pad_input(y);rgb=F.interpolate(xp-yp,size=shape,mode='area')
            means.append(rgb[0,:,v[0,0]].double().sum(1).cpu().numpy());total+=int(v.sum())
            if (i+1)%180==0:print('train thresholds',i+1,'/1620',flush=True)
    arrays=[np.concatenate(v) for v in pool];threshold={}
    for name,a in zip(['t_R','t_S','t_Rf','t_Sf'],arrays):threshold[name]=float(np.quantile(a,.8,method='linear'))
    coverage={}
    for suffix,r,s in [('native',arrays[0],arrays[1]),('feature',arrays[2],arrays[3])]:
        tr=threshold['t_Rf' if suffix=='feature' else 't_R'];ts=threshold['t_Sf' if suffix=='feature' else 't_S']
        masks=quadrants(r,s,np.ones_like(r,dtype=bool),threshold,suffix=='feature')
        coverage[suffix]={'count':len(r),'r_ties':int((r==tr).sum()),'s_ties':int((s==ts).sum()),
            'quadrants':{k:{'count':int(v.sum()),'fraction':float(v.mean())} for k,v in masks.items()},
            'r_pool_sha256':digest(r),'s_pool_sha256':digest(s)}
    initial=json.loads((RUN/'regions.json').read_text())
    initial.update({'status':'frozen','thresholds':threshold,'train_pairs':1620,'train_scenes':270,
                    'tau_r':config()['targets']['tau_r'],'tau_s':tau_s,'coverage':coverage,
                    'rgb_mean_native_valid':(np.sum(means,axis=0)/total).tolist(),'rgb_mean_valid_count':total})
    write_json(RUN/'regions.json',initial);shutil.copy2(RUN/'regions.json',DOC/'regions.json')
    print(json.dumps({'thresholds':threshold,'mean':initial['rgb_mean_native_valid']}),flush=True)


def engineering():
    out=RUN/'A0';checks={};details={}
    regions=json.loads((RUN/'regions.json').read_text())['thresholds']
    for h,w in [(321,481),(481,321),(128,128),(320,480)]:
        x=torch.rand(1,3,h,w,device='cuda');xp,_=pad_input(x);shape=(xp.shape[-2]//2,xp.shape[-1]//2)
        v=valid_grid(h,w,xp.shape[-2:],shape)
        checks[f'valid_{h}_{w}']=int(v.sum())==(h//2)*(w//2)
        m=quadrants(torch.rand_like(v.float()),torch.rand_like(v.float()),v,regions,True)
        checks[f'partition_{h}_{w}']=torch.equal(sum(z.int() for z in m.values()),v.int())
    _,_,train,dev=load_rows();x,y=sample_batch(train,8,128,random.Random(20261124));x=x.cuda();y=y.cuda()
    model=make_model().cuda().train();baseline=build_model(seed=None).cuda().requires_grad_(False);load_checkpoint(baseline,CHECKPOINT)
    pred=model(x);o=model.adapter.outputs
    checks['query_parameters_1635']=sum(p.numel() for p in model.adapter.query.parameters())==1635
    checks['initial_gate_exact_1']=torch.equal(o['g'],torch.ones_like(o['g']))
    checks['step0_patch8']=float((pred-baseline(x)).abs().max())<=1e-6
    # Nonzero delta required to verify cycle-cut and trained-gate gradient contracts.
    with torch.no_grad():model.adapter.delta.weight.normal_(0,1e-3);model.adapter.query.last.weight.normal_(0,1e-3)
    pred=model(x);o=model.adapter.outputs
    on=cycle_loss(pred,o['r2'],x,False);cut=cycle_loss(pred,o['r2'],x,True)
    checks['cycle_forward_identical']=torch.equal(on,cut)
    params=list(model.adapter.delta.parameters())+list(model.adapter.query.parameters())+list(model.adapter.r_head.parameters())
    grads=torch.autograd.grad(cut,params,allow_unused=True,retain_graph=True)
    checks['cut_delta_query_direct_zero']=all(g is None or not g.any() for g in grads[:-2])
    checks['cut_r_head_nonzero']=all(g is not None and g.abs().sum()>0 for g in grads[-2:])
    loss=F.l1_loss(pred,y);loss.backward()
    checks['query_grad_after_delta_nonzero']=sum(float(p.grad.abs().sum()) for p in model.adapter.query.parameters() if p.grad is not None)>0
    checks['backbone_no_grad']=all(p.grad is None for n,p in model.named_parameters() if not p.requires_grad)
    details['cycle_on']=float(on);details['cycle_cut']=float(cut)
    del model,baseline;torch.cuda.empty_cache()
    saved=torch.load(VALID/'T2/final.pth',map_location='cpu',weights_only=False)
    old=RPSAv3('T2').cuda().eval().requires_grad_(False);old.load_state_dict(saved['state'],strict=True)
    new=make_model(old_condition='T2',state=saved['state']).cuda().eval().requires_grad_(False)
    baseline=build_model(seed=None).cuda().eval().requires_grad_(False);load_checkpoint(baseline,CHECKPOINT)
    xp,_=pad_input(image(dev[0],'input').cuda())
    with torch.inference_mode():
        yy=old(xp);normal=new(xp);o=new.adapter.outputs
        checks['strict_old_output_bitwise']=torch.equal(yy,normal)
        d=sum(o['pieces']);checks['delta_split']=float((d-o['delta']).abs().max())<=1e-6
        details['delta_split_max_abs']=float((d-o['delta']).abs().max())
        new.adapter.reuse_reads=True;new.adapter.write_mode='ones';ones=new(xp)
        checks['gate_ones_old_max_abs']=float((ones-yy).abs().max())<=1e-6
        new.adapter.write_mode='all_off';off=new(xp);base=baseline(xp)
        checks['gate_zero_baseline']=float((off-base).abs().max())<=1e-6
        details['gate_ones_max_abs']=float((ones-yy).abs().max());details['all_off_max_abs']=float((off-base).abs().max())
        checks['fixed_reads_checked']=new.adapter.key_invariance_checks==2
        details['old_output_raw_sha256']=digest(yy);details['same_weight_base_sha256']=digest(base)
    checks['all_pass']=all(checks.values())
    write_json(RUN/'engineering_checks.json',{'checks':checks,'details':details,'optimizer_updates':0,'sealed_test_used':False})
    shutil.copy2(RUN/'engineering_checks.json',DOC/'engineering_checks.json')
    print(json.dumps(checks),flush=True)
    if not checks['all_pass']:raise ValueError('Engineering contract failure')


def reproduce():
    import multiprocessing
    _,_,_,dev=load_rows();cache=RUN/'A0/cache';cache.mkdir(exist_ok=True)
    expected={(r['sample_id'],r['condition']):r for r in csv.DictReader((VALID/'endpoint/per_image.csv').open())}
    tolerances=json.loads((RUN/'protocol.json').read_text())['metric_tolerances'];rows=[]
    metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    with concurrent.futures.ProcessPoolExecutor(max_workers=6,mp_context=multiprocessing.get_context('spawn')) as pool:
      for condition in ['T0','T1','T2']:
        if condition=='T0':
            model=build_model(seed=None).cuda().eval().requires_grad_(False);load_checkpoint(model,CHECKPOINT)
        else:
            model=RPSAv3(condition).cuda().eval().requires_grad_(False)
            model.load_state_dict(torch.load(VALID/condition/'final.pth',map_location='cpu',weights_only=False)['state'],strict=True)
        tasks=[]
        with torch.inference_mode():
          for i,row in enumerate(dev):
            key=row['sample_id'].replace('/','_');xp,_=pad_input(image(row,'input').cuda());raw=model(xp)
            # Save before GT scoring, full padded raw and native r2.
            payload={'raw':raw[0].cpu().numpy()}
            if condition!='T0':payload['r2']=model.adapter.outputs['r2'][0].cpu().numpy()
            np.savez_compressed(cache/(condition+'_'+key+'.npz'),**payload)
            y=image(row,'gt').cuda();h,w=y.shape[-2:];clamp=raw[...,:h,:w].clamp(0,1)
            rgb=clamp[0].permute(1,2,0).cpu().numpy();gt=y[0].permute(1,2,0).cpu().numpy()
            ref=expected[(row['sample_id'],condition)]
            fields={'condition':condition,'sample_id':row['sample_id'],'scene_id':row['scene_id'],
                    'output_raw_sha256':digest(raw),'clamped_sha_matches':digest(rgb)==ref['output_sha256'],
                    'lpips':float(metric(clamp,y,normalize=True))}
            tasks.append((pool.submit(evaluate,rgb,gt,'project_rgb_float'),fields,ref))
            if (i+1)%30==0:print('A0 reproduce',condition,i+1,flush=True)
        for task,fields,ref in tasks:
            fields.update(task.result())
            fields['metrics_within_tolerance']=all(abs(fields[k]-float(ref[k]))<=tolerances[k] for k in ['lpips','mse','psnr','ssim'])
            rows.append(fields)
        del model;torch.cuda.empty_cache()
    csv_union(RUN/'A0/reproduction_per_image.csv',rows)
    summary={'images':180,'conditions':['T0','T1','T2'],'all_clamped_sha_matches':all(r['clamped_sha_matches'] for r in rows),
        'all_metrics_within_tolerance':all(r['metrics_within_tolerance'] for r in rows),'optimizer_updates':0,'sealed_test_used':False,
        'cache':'full padded raw FP32 and native r2 .npz; no PNG or quantization','regions_sha256':sha256(RUN/'regions.json')}
    write_json(RUN/'A0/summary.json',summary)
    if not summary['all_metrics_within_tolerance']:raise ValueError('Old metrics not reproduced within predeclared tolerance')
    state('A0 工程验收与旧模型复现完成',f"- 1620训练对全像素精确P80阈值已冻结，原图/原生半分辨率分别定义；RGB均值仅来自训练有效单元。regions.json SHA256 `{summary['regions_sha256']}`。\n- 有效域、四象限覆盖、delta三组切分、gate1/0、cycle cut直接梯度及Query梯度工程验收通过。\n- T0/T1/T2共540张完整dev输出重新推理并缓存raw FP32；全部锁定指标在先验容差内，clamp输出hash全部匹配={summary['all_clamped_sha_matches']}。无优化器更新，允许进入A1。")
    print(json.dumps(summary),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['init','thresholds','engineering','reproduce']);args=ap.parse_args();setup(20261124)
    {'init':initialize,'thresholds':thresholds,'engineering':engineering,'reproduce':reproduce}[args.stage]()
if __name__=='__main__':main()
