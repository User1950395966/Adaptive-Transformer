"""Predeclared paired contrasts, transparent quality guardrails, and auditable handoff."""
import csv,json,shutil,subprocess
from pathlib import Path
import numpy as np
from common import sha256,write_json
from rpsa_v4_common import *

TEXT={'sample_id','scene_id','condition','model','grid','quadrant','channel','na_reason','rain_version','write_mode','branch','prior','indices_sha256','output_sha256','raw_output_sha256'}


def read(path):
    result=[]
    for r in csv.DictReader(Path(path).open()):
        for k,v in list(r.items()):
            if k not in TEXT:
                if v=='':r[k]=None
                elif v=='True':r[k]=True
                elif v=='False':r[k]=False
                else:
                    try:r[k]=float(v)
                    except ValueError:pass
        result.append(r)
    return result


def summarize_rows(rows,keys,metrics):
    groups={}
    for z in rows:groups.setdefault(tuple(z[k] for k in keys),[]).append(z)
    return [{**dict(zip(keys,key)),'metric':m,**boot([z[m] for z in vals if z.get(m) is not None])} for key,vals in groups.items() for m in metrics]


def build():
    assert (RUN/'B2/endpoints_complete.json').exists()
    out=RUN/'final';out.mkdir(exist_ok=True)
    w=[];q=[];r=[];g=[];p=[];k=[]
    for seed in SEEDS:
      for c in CONDITIONS:
        path=RUN/'B2'/str(seed)/c
        w+=read(path/'whole_per_scene.csv');q+=read(path/'quadrants_per_scene.csv')
        r+=read(path/'residual_per_scene.csv');g+=read(path/'gates_per_scene.csv')
        p+=read(path/'priors_per_scene.csv');k+=read(path/'keys_per_scene.csv')
    w0=read(RUN/'A2/whole_per_image.csv');t0=scene_rows([z for z in w0 if z['condition']=='T0'],['condition'])
    wref={z['scene_id']:z for z in t0};scenes=sorted(wref)
    wl={(int(z['seed']),z['condition'],z['write_mode'],z['scene_id']):z for z in w}
    ql={(int(z['seed']),z['condition'],z['write_mode'],z['quadrant'],z['scene_id']):z for z in q}
    formulas={'cycle_main':{'C10':.5,'C00':-.5,'C11':.5,'C01':-.5},
        'query_primary_C11_minus_CM1':{'C11':1,'CM1':-1},
        'interaction':{'C11':1,'C10':-1,'C01':-1,'C00':1},
        'sparse_C11_minus_CD1':{'C11':1,'CD1':-1},
        'cycle_without_query_C10_minus_C00':{'C10':1,'C00':-1},
        'query_cycle_on_C01_minus_C00':{'C01':1,'C00':-1},
        'query_cycle_cut_C11_minus_C10':{'C11':1,'C10':-1}}
    contrasts=[]
    for seed in SEEDS:
      for sid in scenes:
        for contrast,formula in formulas.items():
          for metric in ['mse','psnr','ssim','lpips']:
            v=sum(coef*wl[(seed,c,'normal',sid)][metric] for c,coef in formula.items())
            contrasts.append({'seed':seed,'scene_id':sid,'contrast':contrast,'region':'whole','metric':metric,'difference':v})
          for quad in QUADS:
            for metric in ['contribution','mse','mae','cross_contribution','energy_contribution']:
                vals=[(coef,ql[(seed,c,'normal',quad,sid)].get(metric)) for c,coef in formula.items()]
                v=sum(coef*val for coef,val in vals) if all(val is not None for coef,val in vals) else None
                contrasts.append({'seed':seed,'scene_id':sid,'contrast':contrast,'region':quad,'metric':metric,'difference':v})
        for mode in ['ones','mean','shift_g','shift_prior_inputs','rms','no_bg','no_rain','no_x']:
          for metric in ['mse','psnr','ssim','lpips']:
            v=wl[(seed,'C11','normal',sid)][metric]-wl[(seed,'C11',mode,sid)][metric]
            contrasts.append({'seed':seed,'scene_id':sid,'contrast':'C11_normal_minus_'+mode,'region':'whole','metric':metric,'difference':v})
          for quad in QUADS:
            for metric in ['contribution','mse','mae']:
                a=ql[(seed,'C11','normal',quad,sid)].get(metric);b=ql[(seed,'C11',mode,quad,sid)].get(metric)
                contrasts.append({'seed':seed,'scene_id':sid,'contrast':'C11_normal_minus_'+mode,'region':quad,'metric':metric,'difference':a-b if a is not None and b is not None else None})
        for c in CONDITIONS:
          for metric in ['mse','psnr','ssim','lpips']:
            v=wl[(seed,c,'normal',sid)][metric]-wref[sid][metric]
            contrasts.append({'seed':seed,'scene_id':sid,'contrast':c+'_minus_T0','region':'whole','metric':metric,'difference':v})
    # Keep each seed; pooled estimate averages within scene BEFORE resampling n=30.
    grouped={}
    for z in contrasts:grouped.setdefault((z['scene_id'],z['contrast'],z['region'],z['metric']),[]).append(z['difference'])
    pooled=[]
    for key,vals in grouped.items():
        pooled.append(dict(zip(['scene_id','contrast','region','metric'],key),seed='within_scene_seed_mean',difference=float(np.mean(vals)) if all(v is not None for v in vals) else None))
    contrasts+=pooled
    ci=[]
    group={}
    for z in contrasts:group.setdefault((str(z['seed']),z['contrast'],z['region'],z['metric']),[]).append(z['difference'])
    for key,vals in group.items():
        good=[v for v in vals if v is not None]
        ci.append({**dict(zip(['seed','contrast','region','metric'],key)),**boot(good),
            'negative_scenes':sum(v<0 for v in good),'positive_scenes':sum(v>0 for v in good)})
    csv_union(out/'scene_contrasts.csv',contrasts);csv_union(out/'paired_intervals.csv',ci)
    whole_summary=summarize_rows(w,['seed','condition','write_mode'],['mse','psnr','ssim','lpips','raw_output_mae_to_normal'])
    region_summary=summarize_rows(q,['seed','condition','write_mode','quadrant'],['fraction','mse','contribution','delta_T0_contribution','cross_contribution','energy_contribution'])
    csv_union(out/'whole_summary.csv',whole_summary);csv_union(out/'quadrant_summary.csv',region_summary)
    csv_union(out/'gate_summary.csv',summarize_rows(g,['seed','condition','write_mode','branch','quadrant'],['gate_mean','gate_spatial_variance','raw_gate_spatial_variance','write_rms','ungated_energy','gated_energy']))
    csv_union(out/'prior_summary.csv',summarize_rows(p,['seed','condition','write_mode','prior'],['spearman','mae','hit20']))
    # Sparse sets have equal K=24; dense set contains all C11 keys. Distinguish recall and precision.
    for z in k:
        z['recall_of_C11_keys']=1. if z['condition']=='CD1' else z['overlap_to_C11']
        z['precision_against_C11_keys']=24/64 if z['condition']=='CD1' else z['overlap_to_C11']
        z['key_stat_domain']='all padded windows/queries; valid-cell top20 target zeros outside valid domain'
    csv_union(out/'key_scene_statistics.csv',k)
    csv_union(out/'key_summary.csv',summarize_rows(k,['seed','condition','write_mode','branch'],['recall_of_C11_keys','precision_against_C11_keys','selected_r_top20','selected_s_top20','random_expected_r_top20','random_expected_s_top20','branch_cosine','branch_centered_cosine','bg_entropy','rain_entropy']))
    residual_ci=[]
    for seed in SEEDS:
      for c in CONDITIONS:
       for quad in ['whole']+QUADS:
        rows=[z for z in r if int(z['seed'])==seed and z['condition']==c and z['quadrant']==quad and z['channel']=='RGB']
        by={(z['scene_id'],z['model']):z for z in rows}
        for ref in ['zero','train_mean','R0_raw']:
          for metric in ['mae','mse']:
            diffs=[]
            for sid in scenes:
                a=by[(sid,'r2')].get(metric);b=by[(sid,ref)].get(metric)
                if a is not None and b is not None:diffs.append(a-b)
            residual_ci.append({'seed':seed,'condition':c,'quadrant':quad,'reference':ref,'metric':metric,**boot(diffs),'worse_scenes':sum(v>0 for v in diffs)})
    csv_union(out/'residual_paired_intervals.csv',residual_ci)
    quality=[]
    for seed in SEEDS:
      means={c:{m:float(np.mean([wl[(seed,c,'normal',sid)][m] for sid in scenes])) for m in ['mse','psnr','ssim','lpips']} for c in CONDITIONS}
      zero={m:float(np.mean([wref[sid][m] for sid in scenes])) for m in ['mse','psnr','ssim','lpips']}
      for c in CONDITIONS:
        a=means[c];dense=means['CD1'];lp0=a['lpips']/zero['lpips']-1;lpd=a['lpips']/dense['lpips']-1
        pd=a['psnr']-zero['psnr'];sd=a['ssim']-zero['ssim'];md=a['mse']/zero['mse']-1
        checks={'lpips_vs_T0':lp0<=-.005,'lpips_vs_dense':lpd<=-.0025,'psnr_guardrail':pd>=-.05,'ssim_guardrail':sd>=-.0005,'mse_guardrail':md<=.01}
        quality.append({'seed':seed,'condition':c,'lpips_relative_T0':lp0,'lpips_relative_CD1':lpd,
            'psnr_delta_T0':pd,'ssim_delta_T0':sd,'mse_relative_T0':md,**checks,'all_quality_points_pass':all(checks.values())})
    csv_union(out/'quality_guardrails.csv',quality)
    quality_ci=[]
    ids=np.random.default_rng(20261124).integers(0,30,(10000,30))
    for seed in SEEDS:
      for c in CONDITIONS:
        for metric,ref,threshold,direction in [('lpips','T0',-.005,'upper'),('lpips','CD1',-.0025,'upper'),('mse','T0',.01,'upper'),('psnr','T0',-.05,'lower'),('ssim','T0',-.0005,'lower')]:
            aa=np.array([wl[(seed,c,'normal',sid)][metric] for sid in scenes])
            bb=np.array([wref[sid][metric] if ref=='T0' else wl[(seed,ref,'normal',sid)][metric] for sid in scenes])
            relative=metric in ('lpips','mse')
            samples=aa[ids].mean(1)/bb[ids].mean(1)-1 if relative else (aa-bb)[ids].mean(1)
            point=float(aa.mean()/bb.mean()-1) if relative else float((aa-bb).mean())
            quality_ci.append({'seed':seed,'condition':c,'metric':metric,'reference':ref,'relative':relative,
                'mean':point,'lo95':float(np.quantile(samples,.025)),'hi95':float(np.quantile(samples,.975)),
                'threshold':threshold,'allowed_side':direction,'n':30})
    csv_union(out/'quality_guardrail_intervals.csv',quality_ci)
    training=[]
    for seed in SEEDS:
      for c in CONDITIONS:
        path=RUN/'B1'/str(seed)/c
        logs=read(path/'training.csv');audit=read(path/'loss_gradients.csv')
        st=json.loads((path/'summary.json').read_text())
        for window,subset in [('first100',logs[:100]),('last100',logs[-100:])]:
            training.append({'seed':seed,'condition':c,'window':window,**st['parameters_at_final'],
                'clip_median':float(np.median([z['clip_coefficient'] for z in subset])),
                'r_head_gradient_squared_fraction_median':float(np.median([z['r_head_gradient']**2/z['gradient_before_clip']**2 for z in subset])),
                'query_gradient_median':float(np.median([z['query_gradient'] for z in subset]))})
        for z in audit:
            if c in ('C10','C11','CM1','CD1') and z['loss']=='cycle':
                assert z['delta_gradient']==0 and z['query_gradient']==0 and z['r_head_gradient']>0
    csv_union(out/'training_gradient_summary.csv',training)
    c11quality=all(z['all_quality_points_pass'] for z in quality if z['condition']=='C11')
    def query_rows(contrast):return [z for z in ci if z['seed'] in [str(s) for s in SEEDS] and z['contrast']==contrast and z['region']=='RH_SH' and z['metric']=='contribution']
    spatial=all(z['mean']<0 for z in query_rows('query_primary_C11_minus_CM1'))
    controls=all(all(z['mean']<0 for z in query_rows('C11_normal_minus_'+m)) for m in ['shift_g','rms'])
    assert len(query_rows('query_primary_C11_minus_CM1'))==2
    candidate=c11quality and spatial and controls
    summary={'status':'complete_return_for_audit','training_updates_total':6000,'conditions':6,'seeds':SEEDS,'normal_full_images':2160,'evaluated_outputs_with_controls':5040,
        'exploratory':True,'independent_scene_n':30,'resamples':10000,'bootstrap_seed':20261124,'seed_pooling':'within scene average then resample scenes',
        'candidate_quality_points_both_seeds':c11quality,'query_vs_CM1_RH_SH_same_direction_both_seeds':spatial,
        'query_vs_shift_and_RMS_RH_SH_same_direction_both_seeds':controls,'candidate_combined_points':candidate,
        'decision':'return audit; no additional training/efficiency/sealed test',
        'all_joint_quality_candidates':[c for c in CONDITIONS if all(z['all_quality_points_pass'] for z in quality if z['condition']==c)],
        'intervals_file':'paired_intervals.csv','quality_file':'quality_guardrails.csv','sealed_test_used':False,'optimizer_updates_evaluation':0}
    write_json(out/'summary.json',summary);shutil.copy2(out/'summary.json',DOC/'B2_summary.json')
    return summary,ci,quality


def a_diagnostics():
    out=RUN/'final';a1=read(RUN/'A1/residual_per_image.csv');as1=read(RUN/'A1/residual_per_scene.csv')
    # Complete MAE AND MSE worse-image/scene counts and named scene rain-version order.
    sceneids={}
    for z in a1:sceneids.setdefault(z['scene_id'],set()).add(z['sample_id'])
    versions={(sc,sid):i+1 for sc,sids in sceneids.items() for i,sid in enumerate(sorted(sids,key=lambda s:int(s.split('/')[-1])))}
    comparisons=[]
    for c in ['T1','T2','T3','T4','T5']:
      for quad in ['whole']+QUADS:
        ims=[z for z in a1 if z['condition']==c and z['quadrant']==quad and z['channel']=='RGB']
        ses=[z for z in as1 if z['condition']==c and z['quadrant']==quad and z['channel']=='RGB']
        im={(z['sample_id'],z['model']):z for z in ims};se={(z['scene_id'],z['model']):z for z in ses}
        for ref in ['zero','train_mean','R0_raw']:
          for metric in ['mae','mse']:
            image_diff=[im[(sid,'r2')][metric]-im[(sid,ref)][metric] for sid in {key[0] for key in im} if im[(sid,'r2')].get(metric) is not None and im[(sid,ref)].get(metric) is not None]
            scene_diff=[se[(sid,'r2')][metric]-se[(sid,ref)][metric] for sid in {key[0] for key in se} if se[(sid,'r2')].get(metric) is not None and se[(sid,ref)].get(metric) is not None]
            comparisons.append({'condition':c,'quadrant':quad,'reference':ref,'metric':metric,**boot(scene_diff),'worse_images':sum(v>0 for v in image_diff),'worse_scenes':sum(v>0 for v in scene_diff)})
    csv_union(out/'A1_paired_intervals_and_counts.csv',comparisons)
    rain=[]
    for z in a1:
        if z['channel']!='RGB':continue
        rain.append({**z,'within_scene_rain_ordinal':versions[(z['scene_id'],z['sample_id'])]})
    csv_union(out/'A1_six_rain_versions.csv',rain)
    write_json(out/'A1_version_definition.json',{'ordinal':'numeric sample-id order among the six existing versions of each clean scene; not a physical rain intensity category','all_scenes_six_versions':all(len(x)==6 for x in sceneids.values()),'inference':'same scene remains analysis unit; ordinal table is descriptive'})
    a3=read(RUN/'A3/per_scene.csv')
    csv_union(out/'A3_paired_intervals.csv',summarize_rows(a3,['condition','quadrant'],['delta_T2_mse','delta_T2_contribution','output_mae_to_T2']))
    return comparisons


def report(summary,ci,quality):
    def find(contrast,seed,region,metric):return next(z for z in ci if z['contrast']==contrast and z['seed']==str(seed) and z['region']==region and z['metric']==metric)
    def fmt(z):return f"{z['mean']:+.6g} [{z['lo95']:+.6g}, {z['hi95']:+.6g}]"
    a1=json.loads((RUN/'A1/summary.json').read_text())['results']['T2']
    aq=read(RUN/'A2/quadrants_per_scene.csv');a3=read(RUN/'A3/per_scene.csv')
    text=['# RPSA v4 完整执行与审计交回报告',
       f"\n执行范围：A0–A3与B0–B2全部完成；6条件×2seed×500更新，共6000更新。所有结果是dev探索性验证，30个clean scene为配对单位。没有运行旧V5、长训、效率或sealed test。最终状态：`{summary['status']}`。",
       '\n## 1. 180图r2是否复现局部裁剪观察',
       f"\n完整180对、每场景6雨版本，T2原生有效半分辨率r2的scene平均MAE为 **{a1['whole']['r2_mae']['mean']:.8f}**。相对零预测差 {a1['whole']['paired']['zero']['mean']:+.8f}；相对冻结输出推导的R0差 {a1['whole']['paired']['R0_raw']['mean']:+.8f}。这保留了旧辅助RGB头误差较大的观察，不能外推为雨强先验无信息。",
       '\n| 区域 | r2 MAE | r2−zero MAE | r2−R0 MAE | 相对R0更差图/scene |','|---|---:|---:|---:|---:|']
    for q in ['whole']+QUADS:
        z=a1[q];text.append(f"| {q} | {z['r2_mae']['mean']:.8f} | {z['paired']['zero']['mean']:+.8f} | {z['paired']['R0_raw']['mean']:+.8f} | {z['paired']['R0_raw']['worse_images']}/180; {z['paired']['R0_raw']['worse_scenes']}/30 |")
    worst=max(QUADS,key=lambda q:a1[q]['r2_mae']['mean']);text.append(f"\n以r2绝对MAE排序，最差象限是 **{worst}**。分区解释需补充：r2在两个高雨象限的平均MAE优于恒零参照，而低雨区明显更差；四象限都仍差于R0。因而不能把总体较差改写为每一区都比零差，也不能抹去高雨区的有限预测信息。负值比例、逐通道均值/标准差、Pearson/Spearman、幅度top20命中、NA原因及六雨版本均保存在逐图表。所有主残差均是raw有符号输出；clamp推导参照单独列名。Rself与主输出误差的代数关系不作为独立收益。")
    text+=['\n| B终点seed | 条件 | r2全图MAE | r2−zero MAE区间 | r2−R0 MAE区间 | RGB幅度top20命中 |','|---|---|---:|---:|---:|---:|']
    residual_ci=read(RUN/'final/residual_paired_intervals.csv')
    for seed in SEEDS:
      for condition in CONDITIONS:
        rr=read(RUN/'B2'/str(seed)/condition/'residual_per_scene.csv')
        rr=[z for z in rr if z['model']=='r2' and z['quadrant']=='whole' and z['channel']=='RGB']
        mean=float(np.mean([z['mae'] for z in rr]));hit=[z['magnitude_hit20'] for z in rr if z.get('magnitude_hit20') is not None]
        diffs=[next(z for z in residual_ci if int(z['seed'])==seed and z['condition']==condition and z['quadrant']=='whole' and z['reference']==ref and z['metric']=='mae') for ref in ['zero','R0_raw']]
        text.append('| '+str(seed)+' | '+condition+f' | {mean:.8f} | '+fmt(diffs[0])+' | '+fmt(diffs[1])+' | '+(f'{np.mean(hit):.6f}' if hit else 'NA')+' |')
    text.append('\nB终点的完整四象限/逐通道残差指标另见每条件residual_per_image/per_scene与final/residual_paired_intervals.csv。辅助头与主输出仍是不同对象，r2或Rself的数值不单独计作最终复原收益。')
    text+=['\n## 2. 四象限像素、误差贡献和整图恒等',
           '\n阈值只使用1620训练对全部有效像素精确P80，linear插值，高组严格大于阈值、ties归低。原图/特征网格分别冻结，原图Sobel先计算再padding。原生半网格仅D(valid)==1单元参与主残差。',
           '\n| 象限 | dev像素比例 | T0 MSE贡献 | T2 MSE贡献 | T2−T0贡献 | T2−T1贡献 |','|---|---:|---:|---:|---:|---:|']
    for quad in QUADS:
        rows={c:[z for z in aq if z['condition']==c and z['quadrant']==quad] for c in ['T0','T1','T2']}
        mean=lambda c,k:float(np.mean([z[k] for z in rows[c]]))
        text.append(f"| {quad} | {mean('T2','fraction'):.4%} | {mean('T0','contribution'):.8g} | {mean('T2','contribution'):.8g} | {mean('T2','delta_T0_contribution'):+.8g} | {mean('T2','delta_T1_contribution'):+.8g} |")
    text.append('\n每图的四象限贡献之和重构其整图MSE；方向分解2⟨e0,d⟩+⟨d,d⟩的逐图恒等误差≤1e-12。贡献先平均六雨版本再平均scene；区域条件MSE在scene内按sum SSE/(3 sum N)后平均有效scene。空区域为NA、贡献为0；没有按零mask图计算区域LPIPS。')
    text+=['\n## 3. Key读入与Query写入：诊断和部署证据分开',
        '\nA3仅使用旧T2终点，14条件×180图。每次写入控制都逐元素验证相同Query层输入，并复用不变的key/prior/O_bg/O_rain；GT局部关闭只作用于有效特征单元，其他位置保持1。全关精确恢复冻结T0。以下是关闭相应写入的四象限误差变化，负数表示关闭改善；它们只诊断旧权重，不是可部署GT算法。',
        '\n| 条件 | RH_SH ΔMSE | RH_SL ΔMSE | RL_SH ΔMSE | RL_SL ΔMSE |','|---|---:|---:|---:|---:|']
    for mode in ['no_bg','no_rain','no_x','only_x']+['gt_off_'+b+'_'+q for q in QUADS for b in ['bg','rain']]:
        vals=[float(np.mean([z['delta_T2_mse'] for z in a3 if z['condition']==mode and z['quadrant']==q and z['delta_T2_mse'] is not None])) for q in QUADS]
        text.append('| '+mode+' | '+' | '.join(f'{v:+.7g}' for v in vals)+' |')
    text.append('\n全局关闭bg/rain在两个高雨象限改善RGB误差，在两个低雨象限则损害；关闭x也存在这一取舍。只关闭RH_SH内的分支仍会向其他区域传播，关闭RL_SH内的分支则使四区平均误差均增加。这些结果显示旧权重作用存在位置依赖，不能把所有分支或所有结构位置概括为同一方向。')
    text.append('\nA3揭示的是条件依赖与传播，不能仅凭某个GT关闭获益证明“正确Key写错Query”，也不能由冻结替换不涨分否定训练门。部署Query只读stopgrad(x,r_hat,s_hat)，三个独立门在[.5,1.5]内重标定bg/rain/x；r2/u2仍读取未门控O_rain。终点门方差/直接输出变化单独记录，不作为有效性门槛。')
    text+=['\n## 4. cycle连接、Query、交互与匹配控制',
        '\n同seed内共同模块初值与500个minibatch逐像素hash全部匹配；两seed是共享预训练骨干的新增模块/数据顺序重复。C00/C10冻结并排除Query head；其余4条件启用1635参数Query head。注册、可训练和实际非零梯度元素分开记录：C00/C10为29967/28332/28233，其余条件为29967/29967/29868；旧u_hat输出行99个参数元素无直接梯度。cycle cut只detach D(Yhat)，保留r2梯度及共享prior/clip耦合。',
        '\n差值负数对MSE/贡献/LPIPS有利。区间是10000次paired-scene bootstrap点态95%区间；两seed分开报告，跨seed先在同scene平均再重采样30scene。',
        '\n| 预声明比较/指标 | seed20261124 | seed20261125 | 同scene跨seed均值 |','|---|---:|---:|---:|']
    definitions=[('cycle_main','whole','mse'),('cycle_main','whole','lpips'),('cycle_main','RH_SH','contribution'),
        ('query_primary_C11_minus_CM1','RH_SH','contribution'),('query_primary_C11_minus_CM1','RH_SH','mse'),('query_primary_C11_minus_CM1','whole','lpips'),
        ('interaction','whole','mse'),('interaction','RH_SH','contribution'),('sparse_C11_minus_CD1','RH_SH','contribution'),('sparse_C11_minus_CD1','whole','mse'),('sparse_C11_minus_CD1','whole','lpips')]
    for contrast,region,metric in definitions:
        vals=[fmt(find(contrast,seed,region,metric)) for seed in [*SEEDS,'within_scene_seed_mean']]
        text.append('| '+contrast+' / '+region+' '+metric+' | '+' | '.join(vals)+' |')
    text+=['\n| C11−CM1 象限 | 贡献 seed20261124 | 贡献 seed20261125 | 条件MSE seed20261124 | 条件MSE seed20261125 |','|---|---:|---:|---:|---:|']
    for quad in QUADS:
        text.append('| '+quad+' | '+' | '.join(fmt(find('query_primary_C11_minus_CM1',seed,quad,metric)) for metric in ['contribution','mse'] for seed in SEEDS)+' |')
    text+=['\n| 修正后C11 | 象限 | 方向交叉项贡献 | 修正能量贡献 | C11−T0贡献 |','|---|---|---:|---:|---:|']
    for seed in SEEDS:
        newq=read(RUN/'B2'/str(seed)/'C11/quadrants_per_scene.csv')
        for quad in QUADS:
            values=[z for z in newq if z['write_mode']=='normal' and z['quadrant']==quad]
            text.append('| '+str(seed)+' | '+quad+' | '+' | '.join(f"{np.mean([z[k] for z in values]):+.8g}" for k in ['cross_contribution','energy_contribution','delta_T0_contribution'])+' |')
    text.append('\n本批cycle切断在两seed的整图MSE和RH_SH贡献上均改善，区间均在0以下；它同时牺牲了相对cycle连接条件的一部分LPIPS收益，并未单独保证联合门槛。C11相对CM1的主要RH_SH贡献差在两seed都为正、scene区间均高于0，本候选的空间写入没有超过匹配均值门。RH_SH的因子交互在两seed方向相反，不能假设两项修复可直接相加。')
    text.append('\n方向分解显示seed20261125的两个高雨区交叉项仍为正，当前有界门未纠正该seed的修正方向；seed20261124高雨区交叉项虽为负，修正能量仍超过抵消量。不能由门控非恒定就宣称恢复需求已解决。')
    text+=['\n| C11 normal−同权重控制 / RH_SH贡献 | seed20261124 | seed20261125 |','|---|---:|---:|']
    for mode in ['ones','mean','shift_g','shift_prior_inputs','rms','no_bg','no_rain','no_x']:
        text.append('| '+mode+' | '+' | '.join(fmt(find('C11_normal_minus_'+mode,seed,'RH_SH','contribution')) for seed in SEEDS)+' |')
    text.append('\n同权重C11正常门相对均值/RMS控制的RH_SH贡献差区间均跨0，空间门平移在两seed点估计反向；这些控制未给出稳定空间增量，也不构成统计等效证明。Query输入先验平移有可测的小幅影响，但不能替代C11对CM1的主要质量比较。稀疏相对dense的整图MSE两seed均改善，LPIPS增量却反向，故不保留稳定的联合稀疏优势主张。')
    text.append('\n均值、RMS和平移均固定本层Key及聚合值。RMS门不裁回训练范围，零能量分支单独标记；它匹配每分支写入能量。跨训练条件的r/s与Key可以漂移，其与C11的key召回/精度另表报告，不能声称训练比较完全只改变写门。dense64包含所有C11 key，故召回1、精度24/64；原始keys表的CD1 overlap字段对应精度，最终key表显式区分。')
    text+=['\n| seed | 终点 | LPIPS | PSNR | SSIM | MSE |','|---|---|---:|---:|---:|---:|']
    for seed in SEEDS:
        for condition in CONDITIONS:
            point=json.loads((RUN/'B2'/str(seed)/condition/'summary.json').read_text())['whole']['normal']
            text.append('| '+str(seed)+' | '+condition+' | '+' | '.join(f"{point[m]['mean']:.9g}" for m in ['lpips','psnr','ssim','mse'])+' |')
    text+=['\n## 5. 联合质量候选及独立验证',
       '\n| seed | 条件 | LPIPS相对T0 | LPIPS相对CD1 | PSNR−T0 | SSIM−T0 | MSE相对T0 | 全护栏点估计通过 |','|---|---|---:|---:|---:|---:|---:|---|']
    for z in quality:
        text.append(f"| {z['seed']} | {z['condition']} | {z['lpips_relative_T0']:+.4%} | {z['lpips_relative_CD1']:+.4%} | {z['psnr_delta_T0']:+.6f} | {z['ssim_delta_T0']:+.7f} | {z['mse_relative_T0']:+.4%} | {z['all_quality_points_pass']} |")
    text.append(f"\nC11两seed均通过联合质量点估计：**{summary['candidate_quality_points_both_seeds']}**；RH_SH贡献相对CM1两seed同向改善：**{summary['query_vs_CM1_RH_SH_same_direction_both_seeds']}**；相对平移/RMS控制同向改善：**{summary['query_vs_shift_and_RMS_RH_SH_same_direction_both_seeds']}**。组合候选点估计判断：**{summary['candidate_combined_points']}**。两seed均符合联合质量点估计的条件列表为 `{summary['all_joint_quality_candidates']}`；该列表只表示点估计护栏，不代替Query空间增量或独立验证。完整点态区间、方向、四象限代价必须结合读取，不把相近护栏点估计写成统计等效，也不把未显著自动解释为无效。")
    if not summary['all_joint_quality_candidates']:
        text.append('\n没有条件在两seed同时满足全部联合质量点估计门槛。C11在seed20261124的质量点估计通过，但seed20261125违反PSNR/MSE护栏且LPIPS未优于匹配dense；不能只选第一个seed。C00两seed均重现旧V4的总体取舍：LPIPS改善同时像素误差上升，新seed结果无需逐数相等。')
    text.append('\n本轮优先支持cycle到主输出的连接修复；Query空间机制尚未带来相对均值门的收益。Key仍有信息、Query也影响输出，聚合表示与修正方向可作为后续审计问题；本批不自行加入独立value或新loss。')
    text.append('\n本批结束交回审计，不追加value、loss、K、window、门范围或训练步数。即使某项有益，也仍缺最终独立验证与所选外部方法对照；两seed不能完整估计训练随机性，dev探索不能替代sealed独立验证。内部dense优势不等于胜过外部方法。')
    text+=['\n## 6. 可复算证据与回归',f'\n运行根目录：`{RUN}`；小型协议/summary：`{DOC}`。A1/A2/A3/B1/B2独立目录，raw FP32/r2缓存、全部训练状态、100/500步损失梯度及逐图/scene记录保留。详见evidence_index.json。',
       '\n37项unittest通过；A3初版全局控制执行顺序已保留登记，并由A3_full_metrics严格重放：所有输入-only控制先于GT读取，原MSE/LPIPS/MAE和10080条象限SSE均重现。掩码源图/hash、target负值比例、raw/clamp输出MAE补充见A0/region_cache与A2补表。Query初始化也补强为CPU专属生成器：12组初值hash未变，旧训练CUDA随机流初末完全相同；训练源码版本和修正来源独立归档。新增回归覆盖有效域/四象限/贡献恒等、gate1/0、Query控制不改Key/先验/辅助头、RMS能量、cycle cut及GT诊断仅eval。FP32、TF32关闭，AlexNet LPIPS v0.1使用[0,1]+normalize=True；RGB指标沿用原metrics.evaluate。',
       '\n本批采用[experimental-design技能](/root/.codex/skills/experimental-design/SKILL.md)的配对/因子设计流程。流程来源：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*. [arXiv:2609.00065](https://arxiv.org/abs/2609.00065)。本次直接核对作者条目，当前为v2，2026-09-02修订；该文不提供RPSA性能证据。']
    payload='\n'.join(text)+'\n'
    (RUN/'RPSA_v4_report.md').write_text(payload)
    (DOC/'RPSA_v4执行报告.md').write_text(payload)
    Path('/root/autodl-fs/adaptive_transformer/revision/RPSA_v4执行报告_20261126.md').write_text(payload)


def main():
    summary,ci,quality=build();a_diagnostics();report(summary,ci,quality)
    state('B2 全量评价与本批审计交回完成',f"- 12个固定终点×180对完整图，加C11两seed各8个同权重输入-only控制，共5040输出评价完成；四象限误差贡献与方向分解、r2/先验/key/gate统计和30-scene配对区间已保存。\n- C11两seed联合质量点估计通过={summary['candidate_quality_points_both_seeds']}；相对CM1的RH_SH贡献两seed同向改善={summary['query_vs_CM1_RH_SH_same_direction_both_seeds']}，相对平移/RMS同向改善={summary['query_vs_shift_and_RMS_RH_SH_same_direction_both_seeds']}。不以非恒定门/非零输出差宣布成功，完整区间与四象限代价见报告。\n- 6000更新预算已用完，本批完成后交回审计；没有运行旧V5、长训、效率或sealed test，也不自行加新value/loss重训。\n- 报告：revision/RPSA_v4执行报告_20261126.md；完整证据：runs/rpsa_v4_query_20261124/。")
    print(json.dumps(summary),flush=True)
if __name__=='__main__':main()
