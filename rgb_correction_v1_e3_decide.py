"""Machine-protocol E3 decisions: fixed scene pairing and no rounded threshold comparisons."""
from rgb_correction_v1_e3_core import *

METRICS=['lpips','mse','psnr','ssim']

def numeric(path):
    rr=list(csv.DictReader(Path(path).open()))
    for r in rr:
        for k,v in r.items():
            try:r[k]=float(v)
            except (ValueError,TypeError):pass
    return rr

def values(path):
    rr=numeric(path);assert len(rr)==30 and all(r['images']==6 for r in rr)
    return {r['scene_id']:r for r in rr}

def evaluation(label,seed):return E3/'evaluation'/label/str(seed)/'whole_per_scene.csv'

def reference(label,seed):
    if label=='T0':return OLD/'evaluation/T0/whole_per_scene.csv'
    if label=='parent':return OLD/'evaluation'/f'E2_L_{seed}'/'whole_per_scene.csv'
    return evaluation(label,seed)

def compare(candidate,ref,seed,n=10000):
    a=values(evaluation(candidate,seed));b=values(reference(ref,seed));keys=sorted(a);assert keys==sorted(b)
    ids=np.random.default_rng(20261129).integers(0,30,(n,30));result={};raw=[]
    for m in METRICS:
        x=np.array([a[k][m] for k in keys]);y=np.array([b[k][m] for k in keys]);relative=m in ['mse','lpips']
        draw=x[ids].mean(1)/y[ids].mean(1)-1 if relative else (x-y)[ids].mean(1)
        point=float(x.mean()/y.mean()-1) if relative else float((x-y).mean())
        result[m]={'metric':m,'kind':'relative' if relative else 'delta','mu_C':float(x.mean()),'mu_ref':float(y.mean()),'point':point,
            **{q:float(np.quantile(draw,f)) for q,f in [('q025',.025),('q975',.975),('q05',.05),('q95',.95),('q99',.99),('qB',1-.05/12)]},'scene_n':30,'resamples':n,'bootstrap_seed':20261129}
        for k,xx,yy in zip(keys,x,y):raw.append({'seed':seed,'candidate':candidate,'reference':ref,'scene_id':k,'metric':m,'candidate_value':float(xx),'reference_value':float(yy),'delta':float(xx-yy)})
    return result,raw

def practical(mu,ref,q99):
    return {'mu_C':mu,'mu_ref':ref,'gain':1-mu/ref,'threshold_0p9975_mu_ref':.9975*ref,'practical_pass':mu<=.9975*ref,'q99':q99,'interval_improvement_pass':q99<0,'strong_margin_supported':q99<-.0025}

def choose_candidate(eligible,gains):
    singles=[c for c in ['R','S'] if eligible.get(c,False)]
    if len(singles)==2:
        r=min(gains['R']);s=min(gains['S']);return 'R' if abs(r-s)<=1e-12 or r>s else 'S'
    if singles:return singles[0]
    return 'RS' if eligible.get('RS',False) else None

def learning_usage(label,seed):
    t=json.loads((E3/'E3_A'/label/str(seed)/'summary.json').read_text());e=json.loads((E3/'evaluation'/label/str(seed)/'summary.json').read_text());condition=A_CONDITIONS[label]
    checks={}
    for j,(name,tag) in enumerate([('rain','r'),('structure','s')]):
        if condition[j]=='zero':continue
        checks[tag]={'learned':t['first_learning_pass'] and not t['ten_step_no_change_failure'],'endpoint_weight_nonzero':t['slot_final'][name]['weight_l2']>0,
            'usage':e['usage'][tag],'pass':t['first_learning_pass'] and not t['ten_step_no_change_failure'] and t['slot_final'][name]['weight_l2']>0 and e['usage'][tag]['pass']}
    return {'source_pairing_pass':True,'slots':checks,'pass':all(r['pass'] for r in checks.values())}

def verify_pairing(stage='E3_A',selected=None):
    reports=[]
    for seed in SEEDS:
        base=list(csv.DictReader((E3/'E3_A/0'/str(seed)/'training.csv').open()))
        labels=list(A_CONDITIONS) if stage=='E3_A' else [r['condition'] for r in json.loads((E3/'run_matrix.json').read_text())['potential_B'] if r['seed']==seed and r['condition'].startswith(selected+'_')]
        for label in labels:
            rr=list(csv.DictReader((E3/stage/label/str(seed)/'training.csv').open()));assert len(rr)==500 and [int(r['step']) for r in rr]==list(range(1501,2001))
            for a,b in zip(base,rr):
                assert all(a[k]==b[k] for k in ['z_first108_hash','B_hash','Y_hash','descriptors_hash']),(seed,label,a['step'])
            reports.append({'seed':seed,'condition':label,'batches':500,'common_tensor_hashes_match':True})
    write_json(E3/stage/'pairing_audit.json',{'status':'pass','checks':reports,'full_z_equality_required':False})

def decide_A():
    verify_pairing();out=E3/'E3_A/decision';out.mkdir(exist_ok=False);allints=[];allraw=[];comparisons={}
    def comp(c,r,s):
        v,rr=compare(c,r,s);allraw.extend(rr)
        for m,z in v.items():allints.append({'seed':s,'candidate':c,'reference':r,**z})
        comparisons[(s,c,r)]=v;return v
    for seed in SEEDS:
      for c,r in [('R','0'),('S','0'),('RS','0'),('RS','R'),('RS','S')]:comp(c,r,seed)
      for c in ['0','R','S','RS']:
        comp(c,'T0',seed);comp(c,'parent',seed)
    candidates={};elig={};gains={}
    for label in ['R','S','RS']:
        ss=[]
        for seed in SEEDS:
            zero=comparisons[(seed,label,'0')];t0=comparisons[(seed,label,'T0')];lp=zero['lpips'];p=practical(lp['mu_C'],lp['mu_ref'],lp['q99']);pixel0=pixel_guard(zero);pixelT=pixel_guard(t0);usage=learning_usage(label,seed)
            t0pass=t0['lpips']['mu_C']<=.995*t0['lpips']['mu_ref'] and t0['lpips']['q95']<0
            passed=p['practical_pass'] and p['interval_improvement_pass'] and pixel0['pass'] and pixelT['pass'] and t0pass and usage['pass']
            tags=[]
            if not p['practical_pass']:tags.append('below_0p25')
            if not p['interval_improvement_pass']:tags.append('uncertain_gain')
            if not pixel0['pass'] or not pixelT['pass'] or not t0pass:tags.append('pixel_guard_failure' if not pixel0['pass'] or not pixelT['pass'] else 'T0_LPIPS_failure')
            for s in usage['slots'].values():
                if not s['learned']:tags.append('not_learned')
                if not s['endpoint_weight_nonzero'] or not s['usage']['pass']:tags.append('not_used_at_endpoint')
            ss.append({'seed':seed,'primary_vs_0':p,'pixel_vs_0':pixel0,'pixel_vs_T0':pixelT,'T0_LPIPS':{**t0['lpips'],'point_pass':t0['lpips']['mu_C']<=.995*t0['lpips']['mu_ref'],'interval_pass':t0['lpips']['q95']<0},'learning_and_usage':usage,'eligible':bool(passed),'failure_tags':sorted(set(tags))})
        elig[label]=all(r['eligible'] for r in ss);gains[label]=[r['primary_vs_0']['gain'] for r in ss];candidates[label]={'eligible':elig[label],'minimum_seed_gain':min(gains[label]),'seeds':ss}
    conditional=[]
    for seed in SEEDS:
      for ref in ['R','S']:
        v=comparisons[(seed,'RS',ref)];p=practical(v['lpips']['mu_C'],v['lpips']['mu_ref'],v['lpips']['q99']);pg=pixel_guard(v)
        conditional.append({'seed':seed,'reference':ref,'LPIPS':p,'pixels':pg,'conditional_increment_pass':p['practical_pass'] and p['interval_improvement_pass'] and pg['pass']})
    selected=choose_candidate(elig,gains)
    decision={'stage':'E3_A','status':'quality_candidate_selected' if selected else 'no_eligible_candidate','selected_candidate':selected,'candidates':candidates,'RS_conditional_comparisons':conditional,'B_allowed':selected is not None,
        'formal_updates':6000,'bootstrap_scene_n':30,'LPIPS_family_size':5,'per_contrast_alpha':.01,'dev_exploratory':True}
    csv_write(out/'intervals.csv',allints);csv_write(out/'contrasts_per_scene.csv',allraw);write_json(out/'decision.json',decision)
    e3state('E3-A统一判定',f'- 12个固定终点全部评价后统一判定：{decision["status"]}；候选={selected}。\n- 槽学习/输出依赖、0.25%点门槛、五项q99比较、相对T0与同预算0的像素护栏逐seed见E3_A/decision/decision.json。\n- '+('按预存潜在B矩阵筛选该唯一候选的内容控制。' if selected else '无合格候选，依协议不执行E3-B，交回审计。'))
    print('E3_A_DECISION',decision['status'],selected,flush=True);return selected

def decide_B(selected):
    verify_pairing('E3_B',selected);out=E3/'E3_B/decision';out.mkdir(exist_ok=False);ints=[];raw=[];family=[]
    controls=json.loads(PROTOCOL.read_text())['stages']['E3_B']['possible_controls']
    for control in controls:
        real='RS' if control.startswith('RS_') else control.split('_')[0];executed=real==selected
        ss=[]
        if executed:
            for seed in SEEDS:
                v,rr=compare(real,control,seed,50000);raw.extend(rr)
                for m,z in v.items():ints.append({'seed':seed,'candidate':real,'reference':control,**z})
                lp=v['lpips'];pg=pixel_guard(v)
                ss.append({'seed':seed,'LPIPS':lp,'point_pass':lp['point']<0,'adjusted_interval_pass':lp['qB']<0,'pixels':pg,'pass':lp['point']<0 and lp['qB']<0 and pg['pass']})
        family.append({'real':real,'control':control,'executed':executed,'per_contrast_alpha':.05/12,'seeds':ss if executed else None,'status':'pass' if executed and all(s['pass'] for s in ss) else 'fail' if executed else 'NA'})
    passed=all(r['status']=='pass' for r in family if r['executed'])
    a=json.loads((E3/'E3_A/decision/decision.json').read_text());assert a['selected_candidate']==selected and a['candidates'][selected]['eligible']
    d={'stage':'E3_B','selected_candidate':selected,'status':'prior_content_supported' if passed else 'quality_candidate_content_unresolved','potential_family_size':12,'resamples':50000,'upper_quantile':1-.05/12,'family':family,
        'all_selected_controls_and_seeds_pass':passed,'RS_complementarity_supported':selected=='RS' and passed and all(r['conditional_increment_pass'] for r in a['RS_conditional_comparisons']),'dev_exploratory':True}
    csv_write(out/'intervals.csv',ints);csv_write(out/'contrasts_per_scene.csv',raw);write_json(out/'decision.json',d)
    e3state('E3-B结束判定',f'- 候选{selected}的预声明内容控制全部完成，判定={d["status"]}。未执行家族项记NA，不重新分配alpha，不改选其他A候选。')

def finalize(cache):
    a=json.loads((E3/'E3_A/decision/decision.json').read_text());selected=a['selected_candidate']
    b=json.loads((E3/'E3_B/decision/decision.json').read_text()) if selected else None
    summary={'status':'complete_computation_pending_review','decision':b['status'] if b else a['status'],'selected_candidate':selected,'A_updates':6000,'B_updates':(9000 if selected=='RS' else 4500) if selected else 0,'preflight_updates':0,'sealed_test_used':False,'final_independent_validation':False}
    summary['total_updates']=summary['A_updates']+summary['B_updates'];write_json(E3/'summary.json',summary)
    if not selected:write_json(E3/'E3_B/status.json',{'status':'not_executed','reason':'no_eligible_A_candidate','optimizer_updates':0,'potential_contrasts':12,'family':[{'real':'RS' if c.startswith('RS_') else c.split('_')[0],'control':c,'status':'NA','executed':False,'per_contrast_alpha':.05/12} for c in json.loads(PROTOCOL.read_text())['stages']['E3_B']['possible_controls']]})
    cache.flush();print('E3_COMPUTATION_COMPLETE',json.dumps(summary),flush=True)
