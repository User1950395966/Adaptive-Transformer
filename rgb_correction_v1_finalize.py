"""Predeclared one-sided paired-scene decisions; no training or model selection by checkpoints."""
from rgb_correction_v1_core import *

IDS=np.random.default_rng(20261129).integers(0,30,(10000,30))
METRICS=['mse','lpips','psnr','ssim']

def numeric_rows(path):
    out=[]
    for r in csv.DictReader(Path(path).open()):
        for k,v in r.items():
            try:r[k]=float(v)
            except (TypeError,ValueError):pass
        out.append(r)
    return out

def scenes(label):
    rr=numeric_rows(RUN/'evaluation'/label/'whole_per_scene.csv');assert len(rr)==30 and all(r['images']==6 for r in rr)
    return {r['scene_id']:r for r in rr}

def paired(candidate,reference):
    a=scenes(candidate);b=scenes(reference);keys=sorted(a);assert keys==sorted(b);intervals=[];raw=[]
    for metric in METRICS:
        aa=np.array([a[k][metric] for k in keys]);bb=np.array([b[k][metric] for k in keys])
        for kind in ['delta']+(['relative'] if metric in ['mse','lpips'] else []):
            point=float(aa.mean()/bb.mean()-1) if kind=='relative' else float((aa-bb).mean())
            values=aa[IDS].mean(1)/bb[IDS].mean(1)-1 if kind=='relative' else (aa-bb)[IDS].mean(1)
            z={'candidate':candidate,'reference':reference,'metric':metric,'kind':kind,'point':point,'q025':float(np.quantile(values,.025)),'q975':float(np.quantile(values,.975)),
                'q05':float(np.quantile(values,.05)),'q95':float(np.quantile(values,.95)),'scene_n':30,'replicates':10000,'bootstrap_seed':20261129}
            intervals.append(z)
        for k,x,y in zip(keys,aa,bb):raw.append({'candidate':candidate,'reference':reference,'scene_id':k,'metric':metric,'candidate_value':float(x),'reference_value':float(y),'delta':float(x-y)})
    return intervals,raw

def quality(intervals,lpips_threshold=None):
    def z(metric,kind):return next(r for r in intervals if r['metric']==metric and r['kind']==kind)
    checks=[]
    for metric,kind,bound,op in [('psnr','delta',-.05,'lower'),('ssim','delta',-.0005,'lower'),('mse','relative',.01,'upper')]+([('lpips','relative',lpips_threshold,'lpips')] if lpips_threshold is not None else []):
        r=z(metric,kind)
        point=r['point']>=bound if op=='lower' else r['point']<=bound
        ci=r['q05']>bound if op=='lower' else r['q95']<(.0 if op=='lpips' else bound)
        checks.append({'metric':metric,'kind':kind,'point':r['point'],'point_bound':bound,'q05':r['q05'],'q95':r['q95'],'point_pass':bool(point),'interval_pass':bool(ci),'pass':bool(point and ci)})
    return {'point_pass':all(r['point_pass'] for r in checks),'interval_pass':all(r['interval_pass'] for r in checks),'pass':all(r['pass'] for r in checks),'checks':checks}

def decide(phase):
    out=RUN/'decisions'/phase;out.mkdir(parents=True,exist_ok=False);allints=[];allraw=[];results=[]
    def comparison(a,b):
        ii,rr=paired(a,b);allints.extend(ii);allraw.extend(rr);return ii
    if phase=='E1':
        for seed in SEEDS:
            contrasts={};points=True;intervals=True
            for ref in ['T0','constant']:
                ii=comparison(f'E1_{seed}',ref);mse=next(r for r in ii if r['metric']=='mse' and r['kind']=='delta')
                contrasts[ref]={'mse_delta':mse['point'],'q95':mse['q95'],'point_pass':mse['point']<0,'interval_pass':mse['q95']<0}
                points&=mse['point']<0;intervals&=mse['q95']<0
                if ref=='T0':guards=quality(ii);points&=guards['point_pass'];intervals&=guards['interval_pass']
            results.append({'seed':seed,'references':contrasts,'pixel_noninferiority':guards,'point_pass':bool(points),'interval_pass':bool(intervals),'pass':bool(points and intervals)})
        status='pass' if all(r['pass'] for r in results) else ('inconclusive_local_learnability' if all(r['point_pass'] for r in results) else 'failed_local_learnability')
        decision={'stage':phase,'status':status,'seeds':results,'E2_allowed':status=='pass','formal_updates_completed':3000,'selected_base':None}
    else:
        for seed in SEEDS:
            pp=quality(comparison(f'E2_P_{seed}','T0'),-.005);ll=quality(comparison(f'E2_L_{seed}','T0'),-.005);lp=quality(comparison(f'E2_L_{seed}',f'E2_P_{seed}'),-.0025)
            results.append({'seed':seed,'P_vs_T0':pp,'L_vs_T0':ll,'L_vs_P':lp})
        qp=all(r['P_vs_T0']['pass'] for r in results);ql=all(r['L_vs_T0']['pass'] for r in results);inc=all(r['L_vs_P']['pass'] for r in results)
        if ql and inc:status='selected_L';base='E2-L'
        elif qp:status='selected_P';base='E2-P'
        elif ql:status='candidate_without_resolved_loss_increment';base=None
        else:
            anypoint=all(r['P_vs_T0']['point_pass'] for r in results) or all(r['L_vs_T0']['point_pass'] for r in results)
            status='inconclusive_joint_quality' if anypoint else 'failed_joint_quality';base=None
        decision={'stage':phase,'status':status,'seeds':results,'Q_P':qp,'Q_L':ql,'L_increment_over_P':inc,'selected_base':base,'formal_updates_completed':6000,'further_training_allowed':False}
    csv_write(out/'intervals.csv',allints);csv_write(out/'contrasts_per_scene.csv',allraw);write_json(out/'decision.json',decision)
    print('DECISION',phase,status,flush=True);return decision

def extra_increment():
    from rgb_correction_v1_evaluate import region_stats,summarize_scenes
    index={r['sample_id']:r for r in json.loads((ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache/index.json').read_text())['images']}
    _,_,_,dev=load_rows()
    for seed in SEEDS:
        out=RUN/'evaluation'/f'E2_L_{seed}';rr=[]
        for row in dev:
            key=row['sample_id'].replace('/','_');b=np.load(RUN/'evaluation/T0/maps'/f'{key}.npz')['B'];l=np.load(out/'maps'/f'{key}.npz')['c'];p=np.load(RUN/'evaluation'/f'E2_P_{seed}'/'maps'/f'{key}.npz')['c']
            ids=np.load(ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache'/f'{key}.npz')['full_quadrant_ids'];assert digest(ids)==index[row['sample_id']]['full_mask_sha256']
            masks={q:ids==i for i,q in enumerate(QUADS)};masks.update(RH_union=(ids==0)|(ids==1),SH_union=(ids==0)|(ids==2))
            y=image(row,'gt')[0].numpy();rr.extend(region_stats(np.clip(b+l,0,1),y,np.clip(b+p,0,1),masks,{'sample_id':row['sample_id'],'scene_id':row['scene_id']}))
        csv_write(out/'increment_vs_P_per_image.csv',rr);csv_write(out/'increment_vs_P_per_scene.csv',summarize_scenes(rr,True))

def finalize(cache,lastphase):
    if lastphase=='E2':extra_increment()
    decision=json.loads((RUN/'decisions'/lastphase/'decision.json').read_text());summary={'status':'complete_return_for_audit','last_phase':lastphase,'decision':decision['status'],'selected_base':decision.get('selected_base'),
        'formal_optimizer_updates':decision['formal_updates_completed'],'E0_optimizer_updates':50,'total_optimizer_updates':decision['formal_updates_completed']+50,
        'E2_executed':lastphase=='E2','prior_experiments_executed':False,'sealed_test_used':False,'frozen_hashes_unchanged':cache.frozen_hashes()==cache.frozen_initial,
        'review_status':'pending_independent_review_and_final_archive'}
    write_json(RUN/'summary.json',summary);cache.flush()
    report=['# RGB校正v1：E0–E2执行报告','',f"实际执行至{lastphase}；状态 `{decision['status']}`。E0独立50更新，正式{decision['formal_updates_completed']}更新。所有正式条件的雨纹/结构槽均为0。",'',
        '## E0与工程修复','',
        '五项来源hash匹配，train-only校准冻结。首轮在首图mask hash核验处停止，尚无优化器更新；缓存将输入改为contiguous后，r*归约出现最多1.19e-7舍入差，1个阈值像素变组。原始像素与B逐bit一致。用户要求工程问题自行修复后，按清单5.2改为复用逐图验证来源/尺寸/阈值/hash的冻结mask；未修改区域定义、校准或采样。失败与修复分别归档。',
        '','完整180图T0按原容差复现；非零权重halo、预clamp像素loss、LPIPS梯度、先验槽零权重/梯度/AdamW矩、状态恢复等通过。E0诊断参数未带入正式训练。','',
        '## 端点四项指标','', '| 阶段/seed | LPIPS | PSNR | SSIM | MSE |','|---|---:|---:|---:|---:|']
    for folder in sorted((RUN/'evaluation').iterdir()):
        if not (folder/'summary.json').exists():continue
        m=json.loads((folder/'summary.json').read_text())['means'];report.append(f"| {folder.name} | {m['lpips']:.10g} | {m['psnr']:.9g} | {m['ssim']:.10g} | {m['mse']:.10g} |")
    report+=['','## E1：零/常数参照与像素护栏','']
    e1=json.loads((RUN/'decisions/E1/decision.json').read_text());report.append(f"三个seed统一判断：`{e1['status']}`。")
    for s in e1['seeds']:
        report+=['',f"seed {s['seed']}："]
        for ref,z in s['references'].items():report.append(f"- 对{ref}的MSE配对差={z['mse_delta']:+.10g}，单侧95%上界={z['q95']:+.10g}；点通过={z['point_pass']}，界通过={z['interval_pass']}。")
        for z in s['pixel_noninferiority']['checks']:report.append(f"- {z['metric']}非劣：点={z['point']:+.10g}，q05={z['q05']:+.10g}，q95={z['q95']:+.10g}；点通过={z['point_pass']}，界通过={z['interval_pass']}。")
    report+=['','## E2：感知项增量与共同基座','']
    if lastphase!='E2':report.append('E1阶段门槛未通过，依清单未执行E2-P/E2-L；感知项真实增量、三seed一致性和E2质量不能判断，当前不能选共同基座。没有将工程失败解释成方向失败，也未追加预算。')
    else:
        report.append(f"Q(P)={decision['Q_P']}，Q(L)={decision['Q_L']}，L对P的增量={decision['L_increment_over_P']}；统一选择={decision.get('selected_base')}。")
        for s in decision['seeds']:
            for comp in ['P_vs_T0','L_vs_T0','L_vs_P']:
                report+=['',f"seed {s['seed']} / {comp}："]
                for z in s[comp]['checks']:report.append(f"- {z['metric']}：点={z['point']:+.10g}，q05={z['q05']:+.10g}，q95={z['q95']:+.10g}；点通过={z['point_pass']}，界通过={z['interval_pass']}。")
    report+=['','## 区域方向、幅度与尾部','',
        '四象限贡献、方向交叉项、修正能量均FP64累加；区域条件MSE在scene内按sum SSE/(3 sum N)后平均，贡献按整图分母平均。逐图恒等误差≤1e-12。c是未clamp修正，d=clip(B+c)-B是实际修正，二者分别保存；c与共享T0 B的FP32组合可精确恢复Y_pre/Y_hat。完整四区、RGB偏置/正负比例及越界量见evaluation各端点表。',
        '','## 证据边界','',
        '区间采用30-scene配对bootstrap，seed20261129，10000次；六雨版本先在scene内平均。三个seed逐个判断，没有池化成90个独立scene。dev已反复用于设计且F0经dev选择，本批为探索性开发证据；没有R/S/RS对照、独立数据和外部方法评价，不能宣称先验独立贡献或最终方法目标已达成。',
        '','执行采用experimental-design技能的同seed配对、固定运行顺序与scene重采样流程。流程来源：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. https://arxiv.org/abs/2609.00065（仅为流程来源，不是本方法性能证据）。',
        '',f"完整运行：`{RUN}`。协议/阶段证据见本目录证据快照；独立CSV复算、实际测试数和全文件SHA256验收在最终归档时补充。"]
    text='\n'.join(report)+'\n';date=datetime.now(timezone.utc).strftime('%Y%m%d');name='RGB校正_v1_E0-E2执行报告_'+date+'.md'
    (RUN/name).write_text(text);(DOC.parent/name).write_text(text)
    import shutil
    for file in ['summary.json','calibration.json','calibration_windows.csv','cache_metadata.json','execution_sources_resumed.json']:shutil.copy2(RUN/file,DOC/file)
    for phase in ['E0','E1','E2']:
        dest=DOC.parent/phase;dest.mkdir(exist_ok=True)
        if phase=='E0':
            for p in (RUN/'E0').glob('*.json'):shutil.copy2(p,dest/p.name)
        elif (RUN/'decisions'/phase).exists():
            for p in (RUN/'decisions'/phase).iterdir():shutil.copy2(p,dest/p.name)
        else:write_json(dest/'status.json',{'status':'not_executed','reason':'E1 gate did not pass','optimizer_updates':0})
    state(lastphase+' 本批结束判定',f"- 统一结论={decision['status']}；共同基座={decision.get('selected_base')}。正式更新{decision['formal_updates_completed']}，加E0独立50更新，总计{decision['formal_updates_completed']+50}。\n- 本批到达清单停止点，不执行先验矩阵/长训/效率/sealed test。报告位于11_RGB校正_v1/E0-E2_20261129/{name}；独立复算与归档验收随后补齐。")
    print('COMPUTATION_COMPLETE_PENDING_REVIEW',flush=True)
