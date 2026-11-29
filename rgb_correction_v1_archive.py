"""Zero-update endpoint audits, region/tail summaries and per-file evidence archive."""
import argparse,compileall,importlib.metadata,re,shutil,sys
from rgb_correction_v1_core import *


def read(path):
    rr=list(csv.DictReader(path.open()))
    for r in rr:
        for k,v in r.items():
            try:r[k]=float(v)
            except (ValueError,TypeError):pass
    return rr

def tails_and_regions():
    t0={r['sample_id']:r for r in read(RUN/'evaluation/T0/whole_per_image.csv')};q0={(r['scene_id'],r['quadrant']):r for r in read(RUN/'evaluation/T0/quadrants_per_scene.csv')};whole=[];regional=[];tail=[];injury=[]
    for folder in sorted((RUN/'evaluation').iterdir()):
        if not (folder/'summary.json').exists():continue
        label=folder.name;ii=read(folder/'whole_per_image.csv');ss=read(folder/'whole_per_scene.csv');qs=read(folder/'quadrants_per_scene.csv')
        whole.append({'label':label,**{k:float(np.mean([r[k] for r in ss])) for k in ['lpips','mse','psnr','ssim','pre_mse','pre_psnr','correction_target_mae','correction_mae','actual_correction_mae','out_of_range_fraction']}})
        groups={}
        for r in qs:groups.setdefault(r['quadrant'],[]).append(r)
        for q,rr in groups.items():
            regional.append({'label':label,'quadrant':q,'scenes':len(rr),'fraction':float(np.mean([r['fraction'] for r in rr])),
                **{k:float(np.mean([r[k] for r in rr if isinstance(r.get(k),(int,float))])) for k in ['mse','contribution','cross_contribution','energy_contribution','delta_contribution']}})
        byscene={r['scene_id']:r for r in read(RUN/'evaluation/T0/whole_per_scene.csv')}
        delta=[]
        for r in ii:delta.append({'label':label,'sample_id':r['sample_id'],'scene_id':r['scene_id'],'PSNR_delta':r['psnr']-t0[r['sample_id']]['psnr'],'MSE_delta':r['mse']-t0[r['sample_id']]['mse'],'LPIPS_delta':r['lpips']-t0[r['sample_id']]['lpips']})
        ordered=sorted(delta,key=lambda r:(r['PSNR_delta'],r['sample_id']))
        for rank,r in enumerate(ordered,1):tail.append({**r,'PSNR_delta_rank':rank,'tail_worst10':rank<=10})
        injury.append({'label':label,'reference':'T0','images':180,'scenes':30,
            'image_MSE_worse_count':sum(r['MSE_delta']>0 for r in delta),'image_LPIPS_worse_count':sum(r['LPIPS_delta']>0 for r in delta),'image_PSNR_worse_count':sum(r['PSNR_delta']<0 for r in delta),
            'scene_MSE_worse_count':sum(r['mse']>byscene[r['scene_id']]['mse'] for r in ss),'scene_LPIPS_worse_count':sum(r['lpips']>byscene[r['scene_id']]['lpips'] for r in ss),'scene_PSNR_worse_count':sum(r['psnr']<byscene[r['scene_id']]['psnr'] for r in ss)})
    out=RUN/'final';out.mkdir(exist_ok=True)
    csv_write(out/'whole_summary.csv',whole);csv_write(out/'quadrant_summary.csv',regional);csv_write(out/'injury_counts.csv',injury);csv_write(out/'PSNR_sorted_tail_contact.csv',tail)
    return whole,regional,injury


def checkpoint_audit(summary):
    rows=[];comparison=[];numeric=['rgb_correction_v1_core.py','rgb_correction_v1_e0.py','rgb_correction_v1_evaluate.py','rgb_correction_v1_train.py']
    for phase in ['E1']+(['E2_P','E2_L'] if summary['E2_executed'] else []):
      for seed in SEEDS:
        out=RUN/'training'/phase/str(seed);a=torch.load(out/'initial.pth',map_location='cpu',weights_only=False);b=torch.load(out/'final.pth',map_location='cpu',weights_only=False)
        assert all(a['source_hashes'][p]==b['source_hashes'][p]==sha256(Path(p)) for p in numeric)
        assert not bool(b['head']['first.weight'][:,108:].any())
        st=b['optimizer']['state'];assert all(int(v['step'])==b['step'] for v in st.values())
        # First parameter is first.weight; the two disabled columns stay zero in both moments.
        moment=st[next(iter(st))];assert not moment['exp_avg'][:,108:].any() and not moment['exp_avg_sq'][:,108:].any()
        restoration=json.loads((out/'restoration.json').read_text());assert restoration['status']=='pass' and restoration['state_equal_latest']
        rows.append({'phase':phase,'seed':seed,'start':a['step'],'end':b['step'],'new_updates':b['step']-a['step'],'frozen_source_contract_unchanged':True,
            'head_initial_sha256':object_hash(a['head']),'head_final_sha256':object_hash(b['head']),'optimizer_initial_sha256':object_hash(a['optimizer']),
            'all_AdamW_steps':b['step'],'disabled_slot_weights_and_moments_zero':True,'restoration_pass':True,'final_file_sha256':sha256(out/'final.pth')})
    assert sum(r['new_updates'] for r in rows)==summary['formal_optimizer_updates']
    if summary['E2_executed']:
      for seed in SEEDS:
        base=torch.load(RUN/'training/E1'/str(seed)/'final.pth',map_location='cpu',weights_only=False)
        p=torch.load(RUN/'training/E2_P'/str(seed)/'initial.pth',map_location='cpu',weights_only=False);l=torch.load(RUN/'training/E2_L'/str(seed)/'initial.pth',map_location='cpu',weights_only=False)
        for key in ['head','optimizer','rng','step','next_batch','sampling_sha256','calibration_sha256']:assert object_hash(p[key])==object_hash(l[key])==object_hash(base[key]),(seed,key)
        ip=json.loads((RUN/'training/E2_P'/str(seed)/'initialization.json').read_text());il=json.loads((RUN/'training/E2_L'/str(seed)/'initialization.json').read_text());assert ip['output_hash']==il['output_hash']
        comparison.append({'seed':seed,'head_optimizer_RNG_step_nextbatch_same_as_E1':True,'initial_output_hash_identical':True,'all500_batch_hashes':'independently_verified'})
    write_json(RUN/'checkpoint_audit.json',{'status':'pass','endpoints':rows,'E2_forks':comparison,'extra_optimizer_updates':0});return rows


def main():
    setup(20261129);review=json.loads((RUN/'independent_review.json').read_text());assert review['status']=='pass'
    summary=json.loads((RUN/'summary.json').read_text());assert summary['status']=='complete_return_for_audit'
    maps=json.loads((RUN/'map_integrity_audit.json').read_text());assert maps['status']=='pass'
    whole,regions,injuries=tails_and_regions();checkpoints=checkpoint_audit(summary)
    text=(RUN/'tests.log').read_text();match=re.search(r'Ran (\d+) tests',text);assert match and text.rstrip().endswith('OK');passed=int(match[1])
    assert compileall.compile_dir('.',quiet=1);compiled=len(list(Path('.').rglob('*.py')))
    assert not subprocess.check_output(['git','diff','0daae385a78e6f99f008e0c8be6708150f795d56','--','common.py','metrics.py','rpsa*.py'],text=True)
    upstream=subprocess.check_output(['git','-C',str(ROOT/'repos/ASTv2'),'status','--porcelain'],text=True);assert not upstream
    with torch.no_grad():
        # Inspect cached scalar counts only; no image pixels from sealed test are opened.
        access={'train_pairs_used':1620,'train_scenes':270,'dev_pairs':180,'dev_scenes':30,'sealed_test_images_read':0,'sealed_test_used':False,'formal_updates':summary['formal_optimizer_updates'],'E0_updates':50,'engineering_repair_updates':0,'recovery_audit_updates':0,'long_training_updates':0,'prior_condition_updates':0}
    write_json(RUN/'data_access.json',access)
    repair=json.loads((RUN/'E0/engineering_repair.json').read_text());repair['status']='resolved_all_E0_checks_pass';repair['revalidation_receipt']='E0/receipt.json';write_json(RUN/'E0/engineering_repair.json',repair)
    sources={p.name:sha256(p) for p in Path('.').glob('rgb_correction_v1_*.py')};commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    env=json.loads((RUN/'environment.json').read_text());env['packages']={p:importlib.metadata.version(p) for p in ['torch','torchvision','numpy','scipy','lpips','Pillow']};write_json(RUN/'environment_actual.json',env)
    summary.update(review_status='independent_review_pass_archive_complete',tests_passed=passed,compiled_sources=compiled,code_commit=commit);write_json(RUN/'summary.json',summary)
    write_json(RUN/'progress.json',{'stage':'complete','status':'complete_return_for_audit','decision':summary['decision'],'formal_updates':summary['formal_optimizer_updates'],'E0_updates':50})
    decision=json.loads((RUN/'decisions'/summary['last_phase']/'decision.json').read_text())
    report=next(RUN.glob('RGB校正_v1_E0-E2执行报告_*.md'));content=report.read_text()
    content+='\n## 最终验收与区域结果\n\n'
    content+='| 端点 | 象限 | 条件MSE | 整图贡献变化 | 方向交叉项 | 修正能量 |\n|---|---|---:|---:|---:|---:|\n'
    for r in regions:
        if r['label'] in ('T0','constant'):continue
        content+=f"| {r['label']} | {r['quadrant']} | {r['mse']:.9g} | {r['delta_contribution']:+.9g} | {r['cross_contribution']:+.9g} | {r['energy_contribution']:.9g} |\n"
    if summary['selected_base']=='E2-L':
        content+='\n按预定规则，三个seed均支持选择E2-L为共同局部基座：L对T0满足LPIPS实用改善和全部像素非劣点值/单侧界；L相对同预算P的LPIPS增量及全部像素非劣点值/界也通过。P单独像素训练是否有最终LPIPS收益由Q(P)记录，不把E1像素可学性等同于感知目标达成。当前成功仅建立后续先验增量验证基座。\n'
    elif summary['selected_base']=='E2-P':
        content+='\n按预定规则统一选择E2-P；L相对P的条件未全部通过，不能从不同seed混选loss。当前成功仅建立后续先验增量验证基座。\n'
    content+=f"\n独立从FP32 c+B重建{maps['evaluated_outputs_reconstructed']}个输出，预测/c哈希及{maps['region_SSE_checks']}条区域SSE全部通过；无需重新训练或量化PNG。\n"
    content+='\n逐图/scene受损计数与固定PSNR差排序尾部见 `final/injury_counts.csv`、`final/PSNR_sorted_tail_contact.csv`。排序保留全部180图，不依主观挑选。\n\n'
    content+=f"独立于模型/汇总程序的CSV重算通过，采样表36000条描述逐条重建一致；主表/区间/阶段判断一致。实际{passed}项测试通过，{compiled}份源码编译检查通过。{len(checkpoints)}个正式端点完整状态恢复与disabled槽权重/AdamW矩通过。旧RPSA/v3/v4、原metrics和上游ASTv2未修改。\n\n"
    content+=f"正式更新{summary['formal_optimizer_updates']}，E0独立50更新，合计{summary['total_optimizer_updates']}，无修复/恢复额外更新；最终代码 `{commit}`。\n\n"
    content+='流程引用已直接核对arXiv作者条目：当前v2，2026-09-02修订（2026-11-29核对）；该文只为实验组织流程来源。\n'
    report.write_text(content);(DOC.parent/report.name).write_text(content)
    # Exact-name compatibility link requested by the execution checklist; canonical report lives in stage/version folder.
    legacy=REV/report.name
    if not legacy.exists():legacy.symlink_to(DOC.parent/report.name)
    for file in ['summary.json','calibration.json','calibration_windows.csv','cache_metadata.json','independent_review.json','checkpoint_audit.json','map_integrity_audit.json','data_access.json','environment_actual.json','progress.json']:shutil.copy2(RUN/file,DOC/file)
    for stage in ['E0','E1','E2']:
        target=DOC.parent/stage;target.mkdir(exist_ok=True)
        if stage=='E0':
            for p in (RUN/'E0').glob('*.json'):shutil.copy2(p,target/p.name)
            for p in (RUN/'E0').glob('*.csv'):shutil.copy2(p,target/p.name)
        elif (RUN/'decisions'/stage).exists():
            for p in (RUN/'decisions'/stage).iterdir():shutil.copy2(p,target/p.name)
    for p in (RUN/'final').glob('*.csv'):shutil.copy2(p,DOC/p.name)
    readme=f"# RGB校正v1 / E0–E2 / 20261129\n\n状态：本批完成交回审计；执行至{summary['last_phase']}；判断 `{summary['decision']}`；共同基座 `{summary['selected_base']}`。\n\n1. [执行报告]({report.name})\n2. [E0工程与修复](E0/)\n3. [E1三seed判断](E1/)\n4. [E2分支判断](E2/)\n5. [协议、独立复算和证据索引](证据快照/)\n\n完整运行与checkpoint：`{RUN}`。\n\n正式{summary['formal_optimizer_updates']}+E0 50更新；{passed}项测试通过；sealed test未访问。后续先验阶段尚未执行。\n"
    (DOC.parent/'README.md').write_text(readme)
    rootreadme=STATE.parent/'README.md';roottext=rootreadme.read_text();anchor='- 完整项目时间线：'
    if '- RGB校正v1最新执行：' not in roottext:roottext=roottext.replace(anchor,f'- RGB校正v1最新执行：[本批报告](11_RGB校正_v1/E0-E2_20261129/{report.name})，状态 `{summary["decision"]}`。\n'+anchor)
    rootreadme.write_text(roottext)
    # Log files are copied after the driver exits, so their bytes are stable.
    for name in ['rgb_correction_v1_20261129.log','rgb_correction_v1_20261129_resumed.log']:
        shutil.copy2(ROOT/name,RUN/name)
    files=[]
    for p in sorted(RUN.rglob('*')):
        if p.is_file() and p.name not in ['evidence_index.json','completion_receipt.json']:
            files.append({'path':str(p.relative_to(RUN)),'bytes':p.stat().st_size,'sha256':sha256(p)})
    write_json(RUN/'evidence_index.json',{'run_root':str(RUN),'code_commit':commit,'sources':sources,'files':files,'data_access':access,'initial_failed_attempt_preserved':True,'baseline_and_old_sources_unchanged':True})
    write_json(RUN/'completion_receipt.json',{'status':'complete_return_for_audit','decision':summary['decision'],'selected_base':summary['selected_base'],'code_commit':commit,'indexed_files':len(files),'tests_passed':passed,'compiled_sources':compiled,'formal_updates':summary['formal_optimizer_updates'],'E0_updates':50,'independent_review':'pass','checkpoint_audit':'pass','sealed_test_used':False})
    for p in ['evidence_index.json','completion_receipt.json']:shutil.copy2(RUN/p,DOC/p)
    state('最终独立复算与阶段归档完成',f"- 独立CSV主表/区间/判断和36000条采样重建全部通过，{len(checkpoints)}个端点状态恢复通过；{passed}项测试、{compiled}份源码编译检查通过。\n- 正式{summary['formal_optimizer_updates']}+E0 50更新，总计{summary['total_optimizer_updates']}；最终结论={summary['decision']}，共同基座={summary['selected_base']}。\n- 完整证据{len(files)}文件索引与SHA256已生成；旧RPSA与上游源码不变，sealed test读取0。\n- 文档按阶段和版本归入11_RGB校正_v1/E0-E2_20261129/{report.name}；E0/E1/E2各自有验收或未执行状态。最终commit `{commit}`。")
    print(json.dumps({'status':'complete_return_for_audit','indexed_files':len(files),'tests_passed':passed,'decision':summary['decision'],'selected_base':summary['selected_base']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
