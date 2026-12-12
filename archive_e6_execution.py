"""Persist E6 handoff and independently audit committed training and evaluation evidence."""
import argparse
import json
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

from rgb_correction_v1_core import object_hash, sha256
from rgb_correction_v1_e5_decide import compare, image_table, read_json, record, scene_table
from rgb_correction_v1_e5_ledger import atomic_write, durable_json
from rgb_correction_v1_e5_train import checkpoint_read
from rgb_correction_v1_e6_decide import extension, terminal
from rgb_correction_v1_e6_run import ARCH, E5, E5_SPEC, PRIMARY, ROUTES, RULES, RUN, SEEDS, SPEC, START, T0, state, table, train_pairing


def copy(src,dst):
    if not dst.exists() or sha256(src)!=sha256(dst):
        atomic_write(dst,lambda f:f.write(src.read_bytes()),binary=True)
    assert sha256(src)==sha256(dst)


def preflight():
    dst = ARCH/'E6-0'
    lock = read_json(RUN/'source_lock.json')
    admitted = read_json(RUN/'E6_0/admission.json')
    assert admitted['status']=='pass' and admitted['optimizer_updates']==0 and len(admitted['routes'])==12
    for path in [RUN/'source_lock.json',RUN/'E6_0/admission.json',*sorted((RUN/'sampling').glob('*.csv'))]:
        copy(path,dst/path.name)
    for path,h in lock['frozen_before_updates'].items():
        src = Path(path)
        assert sha256(src)==h
        if src.suffix=='.py' or src.parent==ARCH.parent:
            copy(src,ARCH/'协议和源码'/src.name)
    copy(Path(__file__),ARCH/'协议和源码'/Path(__file__).name)
    atomic_write(dst/'E6-0_来源与批次验收报告.md',lambda f:f.write(
        '# E6-v1 来源与批次验收\n\n'
        '12 个 E5-B step10500 正式父 checkpoint 及其完整训练状态验收通过；E5 文件保持原样。'
        '依据原采样随机流逐条重建 252,000 条历史前缀并锁定后续裁剪表。E5 文件的 `next_batch=None` 原样记录，'
        'E6 的 step10501 批按原规则派生。12 路验证真实批次、原损失、梯度和同期配对。\n\n'
        '零优化器更新，封存测试读取 0。归档含来源锁、采样表与实际批次回执。\n'))


def audit(db, clean):
    lock = read_json(RUN/'source_lock.json')
    assert all(sha256(Path(path))==h for path,h in lock['sources'].items())
    entries = defaultdict(dict)
    missing = []
    for attempt,run,step,batch,completed,detail in db.execute('''SELECT a.id,a.run,a.step,a.batch,c.id AS unused,r.detail
        FROM attempts a LEFT JOIN (SELECT attempt,sequence AS id FROM events WHERE kind='completed') c ON c.attempt=a.id
        LEFT JOIN events r ON r.attempt=a.id AND r.kind='retained' ORDER BY a.id'''):
        if completed is None or detail is None:
            missing.append(dict(id=attempt,run=run,step=step,completed=completed is not None,retained=detail is not None))
            continue
        log=json.loads(detail)
        assert log['step']==step and log['full_z_hash']==batch and step not in entries[run]
        entries[run][step]=(attempt,log)
    if clean:
        assert not missing
    csv_rows = set()
    for path in sorted((RUN/'E6').glob('*/*/training_*.csv')):
        run = str(path.parent.relative_to(RUN/'E6'))
        for r in table(path):
            step = int(r['step'])
            assert (run,step) not in csv_rows and {k:str(v) for k,v in entries[run][step][1].items()}==r
            csv_rows.add((run,step))
    for run, logs in entries.items():
        assert list(logs)==list(range(START+1,max(logs)+1))
    history, total_images, regional_rows, checked_states = {}, 0, 0, 0
    for path in sorted((RUN/'observations').glob('*.json')):
        obs = read_json(path)
        step = obs['step']
        if obs['point_pass']:
            train_pairing(step)
        for run,ep in obs['endpoints'].items():
            cp = RUN/f'E6/{run}/checkpoint_{step}.pth'
            saved = checkpoint_read(cp)
            restore = read_json(cp.parent/f'restoration_{step}.json')
            assert sha256(cp)==ep['checkpoint_sha256']==restore['checkpoint_sha256']
            assert [object_hash(saved[k]) for k in ('head','optimizer','rng','next_batch')]==[
                restore[k+'_sha256'] for k in ('head','optimizer','rng','next_batch')]
            assert saved['parent_sha256']==lock['parents'][run]['checkpoint_sha256'] and saved['sampler_cursor']==step*8
            assert (saved['last_event_id'],saved['last_batch'])==entries[run][step]
            assert all(int(v['step'])==step for v in saved['optimizer']['state'].values())
            checked_states+=1
            folder = RUN/f'evaluation/E6/{run}/{step}'
            p = folder/'whole_per_image.csv'
            assert sha256(p)==ep['csv_sha256']
            rebuilt=compare(p,T0,E5_SPEC)
            assert json.loads(json.dumps(rebuilt))==ep['comparison']
            assert RULES.joint_quality(record(step,rebuilt),E5_SPEC)==ep['quality']
            images = image_table(p)
            total_images+=len(images)
            scenes = table(folder/'whole_per_scene.csv')
            computed = scene_table(images)
            assert len(scenes)==30
            for r in scenes:
                assert all(math.isclose(float(r[m]),v,abs_tol=1e-12) for m,v in zip(('lpips','psnr','ssim','mse'),computed[r['scene_id']]))
            for name in ['quadrants_per_image','increment_vs_B0_per_image']:
                q = folder/f'{name}.csv'
                if not q.exists():
                    assert run.startswith('0/') and name.startswith('increment')
                    continue
                grouped = defaultdict(list)
                for r in table(q):
                    assert abs(float(r['delta_contribution'])-float(r['cross_contribution'])-float(r['energy_contribution']))<=1e-12
                    grouped[r['sample_id']].append(r)
                    regional_rows+=1
                assert set(grouped)==set(images)
                for sid,parts in grouped.items():
                    assert {r['quadrant'] for r in parts}=={'RH_SH','RH_SL','RL_SH','RL_SL'}
                    assert abs(sum(float(r['fraction']) for r in parts)-1)<=1e-12
                    assert abs(sum(float(r['contribution']) for r in parts)-images[sid][-1])<=1e-12
        decision=read_json(RUN/f'decisions/{step}.json')
        status = 'continue' if obs['point_pass'] else 'point_guard_failure'
        assert decision['observation_sha256']==sha256(path)
        history[step] = obs
        if status=='continue' and step in (PRIMARY,SPEC['formal_endpoints']['extension']):
            result = terminal(RUN,E5,step,obs,E5_SPEC,SPEC,ROUTES,SEEDS)
            if step==PRIMARY:
                status,evidence = extension(history,result,SPEC)
                result['extension_evidence']=evidence
            else:
                status='eligible_at_20000' if result['eligible'] else 'no_eligible_at_20000'
            assert json.loads(json.dumps(result))==decision['result']
        assert status==decision['status']
    retained = sum(map(len,entries.values()))
    if clean:
        assert retained==len(csv_rows)
    return dict(retained=retained,unreconciled=missing,csv_rows_checked=len(csv_rows),observations=len(history),
                images_rescored_from_csv=total_images,region_identities_checked=regional_rows,checkpoint_states_checked=checked_states)


def finish():
    dst=ARCH/'E6-A与条件扩展'
    dst.mkdir(parents=True,exist_ok=True)
    result_path=RUN/'execution_result.json'
    result=read_json(result_path) if result_path.exists() else None
    db_path=RUN/'ledger.sqlite3'
    with sqlite3.connect(f'file:{db_path}?mode=ro',uri=True) as db:
        db.backup(sqlite3.connect(dst/'ledger.sqlite3'))
        verified=audit(db,result is not None)
    durable_json(dst/'independent_verification.json',verified)
    index=[]
    for src in sorted(RUN.rglob('*')):
        relative=src.relative_to(RUN)
        if not src.is_file() or any(p.endswith('.partial') for p in relative.parts):
            continue
        if src.name=='run.lock' or src.suffix in ('.sqlite3','.log') or src.name.endswith(('-shm','-wal')):
            continue
        archived=None
        if src.suffix in ('.json','.csv','.pth') and not src.name.startswith('rolling_'):
            archived=dst/relative
            copy(src,archived)
        index.append(dict(path=str(src),sha256=sha256(src),bytes=src.stat().st_size,
                          archive_path=str(archived) if archived else None))
    durable_json(dst/'evidence_index.json',dict(run_root=str(RUN),files=index))
    status=result['status'] if result else 'return_for_audit_engineering_interruption'
    report=dst/'E6-v1_执行报告_20261204.md'
    summary=[f'# E6-v1 执行报告\n\n状态：`{status}`。',
        f'已完成 {verified["observations"]} 个观察回执；{verified["retained"]:,} 次可核验保留更新，'
        f'{len(verified["unreconciled"])} 次未完整留存。独立核验 {verified["checkpoint_states_checked"]} 个 checkpoint 状态、'
        f'{verified["images_rescored_from_csv"]:,} 行逐图指标及 {verified["region_identities_checked"]:,} 条区域恒等式。']
    if result is not None:
        summary.append(f'最后观察 step：{result["step"]}。合格条件：`{result["result"].get("eligible",[])}`。')
        comparisons=result['result'].get('contrasts',[])
        if comparisons:
            summary += ['| Seed | 对照 | LPIPS 增益 (%) | 10500 增益 (%) | 增量 (百分点) | LPIPS q99 |',
                        '| --- | --- | ---: | ---: | ---: | ---: |']
            summary += [f'| {r["seed"]} | {r["contrast"]} | {r["gain_pct"]:+.8f} | {r["gain_10500_pct"]:+.8f} | '
                        f'{r["delta_gain_percentage_points"]:+.8f} | {r["stats"]["lpips"]["q99"]:+.8f} |' for r in comparisons]
    summary += [f'证据索引：`{dst/"evidence_index.json"}`。封存测试读取 0。',
                '后续效用研究使用 E5-A 无先验 step10000 父模型；E6 归档交回审计后，先开展 Oracle 幅度诊断。']
    atomic_write(report,lambda f:f.write('\n\n'.join(summary[:3])+'\n\n'+'\n'.join(summary[3:])+'\n') if len(summary)>4 else f.write('\n\n'.join(summary)+'\n'))
    state('执行归档',f'- 状态 `{status}`；独立复算 {verified["observations"]} 个观察回执，核验 {verified["retained"]:,} 次保留更新。\n- 报告：`{report}`。')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preflight-only',action='store_true')
    args=parser.parse_args()
    preflight()
    if not args.preflight_only:
        finish()


if __name__=='__main__':
    main()
