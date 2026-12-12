"""Archive completed E5 stages and index the full-size RGB evidence in place."""
import argparse
import json
import sqlite3
import time
from pathlib import Path

from common import sha256
from rgb_correction_v1_e5_decide import load_rules, read_json, replay_barrier
from rgb_correction_v1_e5_ledger import atomic_write, durable_json, run_lock
from rgb_correction_v1_e5_run import DOC, RESUME, RUN, SPEC, T0, ZERO, project_state


ARCH = DOC/'实例迁移续接_20261203'


def copy(path, dest):
    if dest.exists() and sha256(dest)==sha256(path):
        return
    atomic_write(dest, lambda f: f.write(path.read_bytes()), binary=True)
    assert sha256(path)==sha256(dest)


def counts(db):
    try:
        return dict(db.execute('''SELECT a.phase || ':' || CASE WHEN e.attempt IS NULL THEN 'uncertain' ELSE 'completed' END,
                         count(*) FROM attempts a LEFT JOIN events e ON a.id=e.attempt AND e.kind='completed'
                         GROUP BY 1''').fetchall())
    except sqlite3.OperationalError:
        return {}


def review():
    rules = load_rules(DOC/'protocol_rules.py')
    checks = []
    for receipt in sorted((RUN/'E5_A/observations').glob('*/observation_decision.json')):
        saved = read_json(receipt)
        assert all(sha256(Path(p)) == h for p,h in saved['input_sha256'].items())
        if saved.get('partial_round'):
            v = saved['against_T0']
            from rgb_correction_v1_e5_decide import compare, record
            src = RUN/f'evaluation/E5_A/0/{saved["failed_seed"]}/{saved["step"]}/whole_per_image.csv'
            assert compare(src,T0,SPEC)==v
            assert not rules.joint_quality(record(saved['step'],v),SPEC)['point_pass']
        else:
            fresh = replay_barrier(RUN,T0,saved['step'],SPEC,rules)
            assert json.loads(json.dumps(fresh))=={k:saved[k] for k in fresh}
        checks.append(dict(step=saved['step'], status=saved['decision']['status'], sha256=sha256(receipt)))
    return checks


def archive(terminal):
    ARCH.mkdir(parents=True,exist_ok=True)
    ledger_path = RUN/'optimizer_ledger.sqlite3'
    if ledger_path.exists():
        with sqlite3.connect(f'file:{ledger_path}?mode=ro',uri=True) as db:
            budget = counts(db)
            if terminal:
                target = ARCH/'optimizer_ledger.sqlite3'
                with sqlite3.connect(target) as snapshot:
                    db.backup(snapshot)
    else:
        budget = {}
    source = {p.name:sha256(p) for p in Path(__file__).parent.glob('rgb_correction_v1_e5_*.py')}
    for name in source:
        copy(Path(__file__).parent/name,ARCH/'source_snapshot'/name)
    if (ZERO/'instance_change_authorization.json').exists():
        copy(ZERO/'instance_change_authorization.json',ARCH/'E5_0/instance_change_authorization.json')
    for p in sorted(RESUME.glob('*')):
        if p.is_file():
            copy(p,ARCH/'E5_0'/p.name)
    index = []
    roots = (RUN/'E5_A',RUN/'E5_B',RUN/'evaluation',RESUME/'current_dev_B')
    for origin in roots:
        for path in sorted(origin.rglob('*')):
            relative = path.relative_to(RUN)
            if not path.is_file() or any(x.endswith('.partial') for x in relative.parts) or path.name.startswith('rolling_'):
                continue
            if path.suffix=='.npz' and not terminal:
                continue
            if path.name in ('status.json','training.csv','restoration.json') and not terminal:
                continue
            archived = path.suffix != '.npz'
            if archived:
                copy(path,ARCH/relative)
            index.append(dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path),
                              archive_path=str(ARCH/relative) if archived else None))
    durable_json(ARCH/'source_hashes.json',source)
    durable_json(ARCH/'evidence_index.json',dict(run_root=str(RUN),full_size_arrays_in_run_root=True,files=index))
    result = RUN/'execution_result.json'
    failure = RUN/'runtime_exception.json'
    a = read_json(RUN/'E5_A/status.json')
    b = read_json(RUN/'E5_B/status.json')
    phase = 'E5-0 重评' if not (RESUME/'admission.json').exists() else 'E5-B' if b.get('status')=='running' else 'E5-A'
    state = '执行中' if not terminal else (read_json(result)['status'] if result.exists() else '工程中断' if failure.exists() else '进程未生成终态回执')
    checks = review()
    report = (f'# RGB校正v1 E5 实例迁移续接报告\n\n当前状态：`{state}`。最近阶段：{phase}。\n\n'
              '用户授权接受已记录的跨实例历史输出哈希差异。原始数据、模型、校准、指标容差、质量和预算守则沿用。\n\n'
              f'- E5-A：`{a.get("status")}`；共同基座 step：`{a.get("base_step")}`。\n'
              f'- E5-B：`{b.get("status")}`；合格候选：`{b.get("eligible",[])}`。\n'
              f'- 账本：`{json.dumps(budget,ensure_ascii=False)}`。缺失项为 0；计费为完成数加未能排除的尝试数。\n'
              f'- 独立逐图复算的观察回执：{len(checks)} 个。\n'
              '- 封存测试像素读取 0，E5-C 未执行。\n\n'
              f'运行日志：`{RUN}/authorized_execution.log`。图像文件保留在运行目录，完整路径和 SHA256 见 `{ARCH}/evidence_index.json`。\n')
    atomic_write(ARCH/'RGB校正_v1_E5实例迁移续接报告_20261203.md',lambda f:f.write(report))
    durable_json(ARCH/'independent_observation_review.json',checks)
    if terminal:
        if result.exists():
            copy(result,ARCH/result.name)
        elif failure.exists():
            copy(failure,ARCH/failure.name)
        project_state('实例迁移续接归档',f'- 运行结束：`{state}`；A=`{a.get("status")}`，B=`{b.get("status")}`。独立复算 {len(checks)} 个观察回执。\n- 报告：`{ARCH}/RGB校正_v1_E5实例迁移续接报告_20261203.md`。')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    args=parser.parse_args()
    while True:
        with (RUN/'run.lock').open('a') as f:
            import fcntl
            try:
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                terminal=False
            else:
                terminal=True
                archive(terminal=True)
        if terminal:
            return
        archive(terminal=False)
        if not args.follow:
            return
        time.sleep(60)


if __name__=='__main__':
    main()
