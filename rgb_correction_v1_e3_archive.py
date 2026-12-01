"""Zero-update final E3 checkpoint/source/region audits and phase-version report."""
import compileall,importlib.metadata,re
from rgb_correction_v1_e3_core import *
from rgb_correction_v1_e3_decide import numeric,compare


def loadmap(label,seed,key):
    if label=='T0':return np.load(OLD/'evaluation/T0/maps'/f'{key}.npz')['B']
    b=np.load(OLD/'evaluation/T0/maps'/f'{key}.npz')['B']
    c=np.load((OLD/'evaluation'/f'E2_L_{seed}'/'maps' if label=='parent' else E3/'evaluation'/label/str(seed)/'maps')/f'{key}.npz')['c']
    return np.clip(b+c,0,1)

def extra_regions():
    tr,dev=rows();whole=[];regional=[];tail=[];damage=[]
    for folder in sorted((E3/'evaluation').glob('*/*')):
        if not (folder/'summary.json').exists():continue
        seed=int(folder.name);label=folder.parent.name;wr=numeric(folder/'whole_per_image.csv');ss=numeric(folder/'whole_per_scene.csv')
        whole.append({'condition':label,'seed':seed,**{m:float(np.mean([r[m] for r in ss])) for m in ['lpips','mse','psnr','ssim','pre_mse','pre_psnr','c_mae','actual_correction_mae','out_of_range_fraction']}})
        refs=['T0','parent','0']
        allreg=[]
        for ref in refs:
            rp=OLD/'evaluation/T0' if ref=='T0' else OLD/'evaluation'/f'E2_L_{seed}' if ref=='parent' else E3/'evaluation/0'/str(seed)
            ri={r['sample_id']:r for r in numeric(rp/'whole_per_image.csv')};rs={r['scene_id']:r for r in numeric(rp/'whole_per_scene.csv')}
            dr=[]
            for r in wr:
                old=ri[r['sample_id']];dr.append({'candidate':label,'seed':seed,'reference':ref,'sample_id':r['sample_id'],'scene_id':r['scene_id'],**{m+'_delta':r[m]-old[m] for m in ['mse','lpips','psnr','ssim']}})
            for rank,r in enumerate(sorted(dr,key=lambda r:(r['psnr_delta'],r['sample_id'])),1):tail.append({**r,'PSNR_delta_rank':rank,'worst10':rank<=10})
            bad={'candidate':label,'seed':seed,'reference':ref,'images':180,'scenes':30}
            for m in ['mse','lpips','psnr','ssim']:
                ni=sum(r[m+'_delta']>0 if m in ['mse','lpips'] else r[m+'_delta']<0 for r in dr)
                ns=sum(r[m]>rs[r['scene_id']][m] if m in ['mse','lpips'] else r[m]<rs[r['scene_id']][m] for r in ss)
                bad.update({m+'_image_worse_count':ni,m+'_image_worse_fraction':ni/180,m+'_scene_worse_count':ns,m+'_scene_worse_fraction':ns/30})
            damage.append(bad)
            for row in dev:
                sid=row['sample_id'];key=sid.replace('/','_');pred=loadmap(label,seed,key);base=loadmap(ref,seed,key);y=image(row,'gt')[0].numpy()
                ids=np.load(ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache'/f'{key}.npz')['full_quadrant_ids'];masks={q:ids==j for j,q in enumerate(QUADS)}
                reg=region_stats(pred,y,base,masks,{'sample_id':sid,'scene_id':row['scene_id'],'reference':ref})
                allreg.extend(reg)
            for q in QUADS:
                qrr=summarize_scenes([r for r in allreg if r['reference']==ref and r['quadrant']==q],True)
                regional.append({'condition':label,'seed':seed,'reference':ref,'quadrant':q,**{m:float(np.mean([r[m] for r in qrr if r[m] is not None])) for m in ['mse','fraction','contribution','delta_contribution','cross_contribution','energy_contribution']}})
        csv_write(folder/'regional_all_references_per_image.csv',allreg)
        scene=[]
        for ref in refs:scene.extend(summarize_scenes([r for r in allreg if r['reference']==ref],True))
        csv_write(folder/'regional_all_references_per_scene.csv',scene)
    out=E3/'final';out.mkdir(exist_ok=True);csv_write(out/'whole_summary.csv',whole);csv_write(out/'quadrant_all_references_summary.csv',regional);csv_write(out/'PSNR_tail_contact.csv',tail);csv_write(out/'damage_counts_and_fractions.csv',damage)
    return whole,regional


def checkpoints():
    reports=[]
    for stage in ['E3_A','E3_B']:
      for path in sorted((E3/stage).glob('*/*/final.pth')):
        initial=torch.load(path.parent/'initial.pth',map_location='cpu',weights_only=False);final=torch.load(path,map_location='cpu',weights_only=False);seed=final['seed'];parent=torch.load(PARENT[seed],map_location='cpu',weights_only=False)
        for name in ['head','optimizer','rng']:assert object_hash(initial[name])==object_hash(parent[name]),(path,name)
        assert initial['step']==1500 and final['step']==2000
        assert all(int(s['step'])==2000 for s in final['optimizer']['state'].values())
        latest=torch.load(path.parent/'latest.pth',map_location='cpu',weights_only=False)
        for name in ['head','optimizer','rng','step','next_batch']:assert object_hash(final[name])==object_hash(latest[name])
        report=json.loads((path.parent/'restoration.json').read_text());assert report['status']=='pass'
        reports.append({'stage':stage,'condition':final['condition'],'seed':seed,'initial_all_state_matches_parent':True,'end_step':2000,'new_updates':500,'latest_final_equal':True,'restoration':'pass','final_sha256':hfile(path)})
    write_json(E3/'checkpoint_audit.json',{'status':'pass','checks':reports,'optimizer_updates':0});return reports


def main():
    setup(20261129);review=json.loads((E3/'independent_review.json').read_text());assert review['status']=='pass'
    summary=json.loads((E3/'summary.json').read_text());a=json.loads((E3/'E3_A/decision/decision.json').read_text());b=json.loads((E3/'E3_B/decision/decision.json').read_text()) if a['selected_candidate'] else None
    whole,regions=extra_regions();cp=checkpoints();assert sum(r['new_updates'] for r in cp)==summary['total_updates']
    tests=(E3/'tests.log').read_text();m=re.search(r'Ran (\d+) tests',tests);assert m and tests.rstrip().endswith('OK');nt=int(m[1]);assert compileall.compile_dir('.',quiet=1);compiled=len(list(Path('.').rglob('*.py')))
    # Old scientific implementation and prior run are immutable.
    oldindex=json.loads((OLD/'evidence_index.json').read_text());old_checks=[]
    for r in oldindex['files']:
        p=OLD/r['path'];assert p.stat().st_size==r['bytes'] and hfile(p)==r['sha256'],r['path']
    oldsrc=subprocess.check_output(['git','diff','a722704f5fd0cffb1f08865ad2d26830d64503d9','--','rgb_correction_v1_core.py','rgb_correction_v1_e0.py','rgb_correction_v1_evaluate.py','rgb_correction_v1_train.py','rgb_correction_v1_finalize.py','common.py','metrics.py','rpsa*.py'],text=True);assert not oldsrc
    assert not subprocess.check_output(['git','-C',str(ROOT/'repos/ASTv2'),'status','--porcelain'],text=True)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    sources={p.name:hfile(p) for p in Path('.').glob('rgb_correction_v1_e3_*.py')}
    environment={'torch':torch.__version__,'python':sys.version,'device':torch.cuda.get_device_name(0),'TF32':False,'FP32':True,'packages':{x:importlib.metadata.version(x) for x in ['torch','torchvision','numpy','scipy','lpips','Pillow']}}
    write_json(E3/'environment.json',environment)
    # Identical frozen modules are instantiated in every arm; count actual parameter elements.
    from common import build_model
    from rpsa_model import PriorPredictor
    from rpsa_v3_common import StructurePredictor
    import lpips
    frozen_models={'F0':build_model(seed=None),'rain':PriorPredictor(96),'structure':StructurePredictor(),'LPIPS':lpips.LPIPS(net='alex',version='0.1')}
    frozen_counts={k:sum(p.numel() for p in model.parameters()) for k,model in frozen_models.items()}
    write_json(E3/'parameter_counts.json',{'registered_head':22915,'trainable_head':22915,'frozen_by_module':frozen_counts,'frozen_total':sum(frozen_counts.values()),'all_conditions_same_schema':True,'actual_gradient_elements':'per-step training CSV; zero slots have 64 inactive elements','audit_optimizer_updates':0})
    del frozen_models
    access={'sealed_test_pixels_read':0,'sealed_test_used':False,'preflight_optimizer_updates':0,'A_updates':summary['A_updates'],'B_updates':summary['B_updates'],'total_updates':summary['total_updates'],'long_training_updates':0,'new_architecture_or_loss':False,'original_E0_E2_files_verified':len(oldindex['files'])}
    write_json(E3/'data_access.json',access)
    summary.update(status='complete_return_for_audit',independent_review='pass',tests_passed=nt,compiled_sources=compiled,code_commit=commit,original_evidence_unchanged=True);write_json(E3/'summary.json',summary)
    report=['# RGB校正v1 E3执行报告','',f"实际完成E3-0、E3-A"+('及条件E3-B。' if b else '；无候选时E3-B未执行。'),'',f"最终判定：`{summary['decision']}`；选中内容验证候选：`{a['selected_candidate']}`。本批总更新{summary['total_updates']}，预检0更新。",'',
      '## E3-0：来源、状态、路由与工程验收','',
      '三个E2-L step1500 parent、校准、先验、数据manifest和冻结区域hash逐项核验。2000步采样表独立重建，前1500步36000条描述精确复现；所有A和潜在B顺序在正式矩阵前冻结。参数22915/可训练22915，具名AdamW映射、全部参数组选项、每参数step和RNG完整继承；各组独立状态，输出层不重新初始化。',
      '', '早期执行脚本存在协议字段读取、batch解包/字典索引、条件字符串、halo尺寸和AdamW日志采集错误，均发生在首次optimizer.step前，总更新0。原现场保存在invalidated/pre_update_implementation；上一版不完整预检“通过”已由完整E3-0取代。修复未改变已执行训练数值路径。',
      '', '完整E3-0检查活动槽既定loss梯度非零、禁用槽梯度为零、共同前108通道/B/Y一致。完整预测管道禁止GT读取，随后替换GT改变评分但预测hash相同；奇数尺寸非零头halo一致。三个原E2-L终点共540张输出及四指标按锁定容差全部复现。',
      '', '训练批准备在首个端点评价后启用纯记录开销优化：省去未使用的整图CPU哈希拷贝，actual z/B/Y及所有必要批次hash四条件逐bit核验相同；不改变优化器或数值路径，见engineering_runtime_cache_equivalence.json。',
      '', '## E3-A：固定矩阵与先验额外收益','', '| 条件 | seed | LPIPS | PSNR | SSIM | MSE |','|---|---:|---:|---:|---:|---:|']
    for r in whole:report.append(f"| {r['condition']} | {r['seed']} | {r['lpips']:.10g} | {r['psnr']:.9g} | {r['ssim']:.10g} | {r['mse']:.10g} |")
    report+=['','0组与先验组均从相同E2-L起点继续500步；主对比是同seed同预算A-0，原E2-L仅作为起点参照。前108通道/B/Y/批次描述逐步hash一致，条件槽分别记录。', '', '| 候选 | seed | 相对0 LPIPS收益 | 0.9975×mu_0 | q99相对差 | 0.25%点通过 | 像素对0 | 使用证据 | eligible |','|---|---:|---:|---:|---:|---|---|---|---|']
    for label,c in a['candidates'].items():
      for s in c['seeds']:
        p=s['primary_vs_0'];report.append(f"| {label} | {s['seed']} | {100*p['gain']:.6f}% | {p['threshold_0p9975_mu_ref']:.12g} | {p['q99']:+.9g} | {p['practical_pass']} | {s['pixel_vs_0']['pass']} | {s['learning_and_usage']['pass']} | {s['eligible']} |")
    report+=['','点标准用未四舍五入的mu_C≤0.9975×mu_0；区间只要求q99<0，另列q99<−0.0025的strong_margin_supported，不混为已证明至少0.25%。五项LPIPS对比完整保存。', '', '### 各种子质量护栏及学习/使用状态','']
    for label,c in a['candidates'].items():
      for s in c['seeds']:
        report.append(f"- {label} seed{s['seed']}：失败标签={s['failure_tags']}；对T0 LPIPS点通过={s['T0_LPIPS']['point_pass']}、界通过={s['T0_LPIPS']['interval_pass']}。")
        for ref,key in [('0','pixel_vs_0'),('T0','pixel_vs_T0')]:
          for metric,z in s[key]['checks'].items():report.append(f"  - 对{ref} {metric}：点={z['point']:+.9g}，q05={z['q05']:+.9g}，q95={z['q95']:+.9g}；点={z['point_pass']}，区间={z['interval_pass']}。")
        for slot,z in s['learning_and_usage']['slots'].items():
          u=z['usage'];report.append(f"  - 槽{slot}：首步学习={z['learned']}，终点权重非零={z['endpoint_weight_nonzero']}；置零输出RMS={u['mean_scene_drop_RMS']:.9g}，重复噪声={u['mean_scene_repeat_RMS']:.9g}，分辨界={u['threshold']:.9g}，超界scene={u['scenes_above_threshold']}/30，通过={u['pass']}。")
    report+=['','## E3-B：同槽内容控制','']
    if not b:report.append('A无eligible候选，按协议未执行任何B前向/训练；12项潜在家族标记NA，不重新分配alpha。当前不能由先验有梯度、非零权重或输出依赖宣布先验内容有效。')
    else:
        report.append(f"按单先验优先/min_seed(gain)/固定tie规则唯一选择{a['selected_candidate']}；所有B控制从原E2-L重新继承状态，使用同样500批，真实候选与0组复用。B状态={b['status']}。")
        for r in b['family']:
            if not r['executed']:report.append(f"- {r['real']}−{r['control']}：NA。")
            else:
                for s in r['seeds']:report.append(f"- {r['real']}−{r['control']} seed{s['seed']}：LPIPS相对差={s['LPIPS']['point']:+.9g}，q_(1−.05/12)={s['LPIPS']['qB']:+.9g}，像素通过={s['pixels']['pass']}，联合通过={s['pass']}。")
        report.append(f"RS互补支持={b['RS_complementarity_supported']}。B只检验选中候选，不在失败后切换另一A候选。")
    report+=['','## 区域方向、幅度与尾部','', '| 候选 | seed | 相对参照 | 象限 | MSE贡献差 | 方向交叉项 | 修正能量 |','|---|---:|---|---|---:|---:|---:|']
    for r in regions:
        if r['reference']=='0':report.append(f"| {r['condition']} | {r['seed']} | 0 | {r['quadrant']} | {r['delta_contribution']:+.9g} | {r['cross_contribution']:+.9g} | {r['energy_contribution']:.9g} |")
    report+=['','四象限条件MSE按scene内sum SSE/(3 sum N)后平均，贡献按整图分母逐图/scene平均，均FP64累加，贡献及方向恒等逐图误差≤1e-12。相对T0/原E2-L/同预算0的完整区域表、受损图像/scene比例和固定PSNR差排序全部图像尾部在final目录，未漏报低雨区。c和实际clamp后修正分开记录，正常c+只读共享B可逐bit恢复输出。',
      '', '所有同权重normal/drop/mean/shift及真实normal重复前向先于GT读取；输出差异仅说明依赖，恢复增量由匹配训练对比与B检验。每种干预的四指标、四象限和输入hash保留，未对masked图计算LPIPS。',
      '', '## 验收与研究边界','',f"独立复算：{review['normal_outputs_FP32_reconstructed']}个正常输出重建、{review['region_SSE_checks']}条SSE、48000条采样描述与阶段决定通过；区间最大差{review['max_interval_arithmetic_error']:.3g}。{nt}项测试、{compiled}份源码编译检查通过，{len(cp)}个端点完整状态恢复通过。旧E0–E2 {len(oldindex['files'])}证据文件逐文件hash不变。最终commit `{commit}`。",'',
      '本dev已重复使用，F0经dev选择，三个seed只补充新增训练重复性；不宣称确认性独立验证或优于外部方法。A/B分阶段开发分析不合并声称新的确认性家族错误率。本批按停止点交回审计，不追加seed/loss/架构/长训/效率/sealed test。',
      '', '流程采用experimental-design技能的配对、容量控制、分阶段规则与scene重采样；流程来源：Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. https://arxiv.org/abs/2609.00065。仅为流程来源，不提供本方法性能证据。',
      '',f'运行证据：`{E3}`；规范文档目录：`{E3DOC}`。']
    reportname='RGB校正_v1_E3执行报告_'+datetime.now(timezone.utc).strftime('%Y%m%d')+'.md';content='\n'.join(report)+'\n';(E3/reportname).write_text(content);(E3DOC/reportname).write_text(content)
    for stage in ['E3_0','E3_A','E3_B']:
        dest=E3DOC/stage;dest.mkdir(exist_ok=True)
        if stage=='E3_0':
            for p in (E3/stage).glob('*.json'):shutil.copy2(p,dest/p.name)
        if (E3/stage/'decision').exists():shutil.copytree(E3/stage/'decision',dest/'decision',dirs_exist_ok=True)
        elif (E3/stage/'status.json').exists():shutil.copy2(E3/stage/'status.json',dest/'status.json')
    doc=E3DOC/'证据快照';doc.mkdir(exist_ok=True)
    for p in E3.glob('*.json'):shutil.copy2(p,doc/p.name)
    for p in (E3/'final').glob('*.csv'):shutil.copy2(p,doc/p.name)
    (E3DOC/'执行结果索引.md').write_text(f'# E3执行结果\n\n状态：{summary["decision"]}；本批完成交回审计。\n\n- [执行报告]({reportname})\n- [E3-0](E3_0/)\n- [E3-A](E3_A/)\n- [E3-B](E3_B/)\n- [证据索引](证据快照/)\n\n新增优化器更新：{summary["total_updates"]}；sealed test读取0。\n')
    stage_index=E3DOC.parent/'README.md'
    if 'E3执行结果' not in stage_index.read_text():
        with stage_index.open('a') as f:f.write(f'\n\n## E3执行结果\n\n- [实际执行报告](E3_先验增量_20261129/{reportname})：{summary["decision"]}；{summary["total_updates"]}次更新；本批完成交回审计。\n')
    root_index=STATE.parent/'README.md'
    if '- RGB校正v1 E3最新执行：' not in root_index.read_text():
        with root_index.open('a') as f:f.write(f'\n- RGB校正v1 E3最新执行：[执行报告](11_RGB校正_v1/E3_先验增量_20261129/{reportname})，状态 `{summary["decision"]}`。\n')
    # Index only stable files after all computation/review logs have closed.
    indexed=[{'path':str(p.relative_to(E3)),'bytes':p.stat().st_size,'sha256':hfile(p)} for p in sorted(E3.rglob('*')) if p.is_file() and p.name not in ['evidence_index.json','completion_receipt.json']]
    write_json(E3/'evidence_index.json',{'run_root':str(E3),'code_commit':commit,'sources':sources,'files':indexed,'old_E0_E2_unchanged':True,'initial_failed_runs':'invalidated/pre_update_implementation','data_access':access})
    write_json(E3/'completion_receipt.json',{'status':'complete_return_for_audit','decision':summary['decision'],'selected_candidate':a['selected_candidate'],'A_updates':summary['A_updates'],'B_updates':summary['B_updates'],'optimizer_updates':summary['total_updates'],'preflight_updates':0,'tests_passed':nt,'compiled_sources':compiled,'indexed_files':len(indexed),'code_commit':commit,'sealed_test_used':False})
    for name in ['evidence_index.json','completion_receipt.json']:shutil.copy2(E3/name,doc/name)
    e3state('最终报告与归档完成',f'- 判定={summary["decision"]}；候选={a["selected_candidate"]}。A更新{summary["A_updates"]}，B更新{summary["B_updates"]}，总计{summary["total_updates"]}；预检/恢复额外更新0。\n- 独立CSV/输出重建与采样复算通过，{nt}项测试、{compiled}份源码编译检查通过，{len(cp)}个状态恢复通过；旧E0–E2全部hash未变。\n- 报告：11_RGB校正_v1/E3_先验增量_20261129/{reportname}；规范阶段目录下E3_0/A/B及证据快照已收纳。sealed test读取0，完成后交回审计。')
    print('ARCHIVED',len(indexed),summary['decision'],flush=True)
if __name__=='__main__':main()
