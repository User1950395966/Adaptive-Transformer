"""Small, reproducible receipt for this bounded GPU diagnostic stage."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from common import ROOT, sha256, write_json


def main():
    project=ROOT/'project'
    runs=[ROOT/'runs/m4_controlled_v1',ROOT/'runs/m4_confirmation_v2']
    for run in runs:
        assert json.loads((run/'completion.json').read_text())['status']=='complete'
        assert len(list(run.glob('scene_*.json')))==30
    assert json.loads((ROOT/'runs/m4_confirmation_v1/failure.json').read_text())['type']=='AssertionError'
    assert sha256(ROOT/'runs/m3_baseline_rain200l_v2_seed100/best.pth')=='46b4ef422a2729af2ecb53fc8770afceff6894702fd457a894562712b7c5e72a'
    assert sha256(ROOT/'manifests/rain200l_v1/pairs.jsonl')=='c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214'
    tests=ROOT/'runs/m4_controlled_statistics_tests.log'
    assert 'Ran 11 tests' in tests.read_text() and tests.read_text().rstrip().endswith('OK')
    docs=Path('/root/autodl-fs/adaptive_transformer')
    paths=[ROOT/'runs/m3_baseline_review_2026-10-31/review.json',tests,
           docs/'受控基线与M4诊断报告_2026-10-31.md',docs/'M4复核与阶段判断_2026-10-31.md']
    for run in runs:
        paths+=list(run.glob('*.json'))+list(run.glob('*.csv'))+list(run.glob('*.pdf'))+list(run.glob('*.md'))
    paths+=list((project/'configs').glob('diagnostic*.json'))+[project/'configs/local_degradation_followup_v1.json']
    commit=subprocess.check_output(['git','-C',str(project),'rev-parse','HEAD'],text=True).strip()
    dirty=subprocess.check_output(['git','-C',str(project),'status','--porcelain'],text=True)
    assert not dirty,dirty
    receipt={'timestamp_utc':datetime.now(timezone.utc).isoformat(),'project_commit':commit,'project_clean':True,
             'baseline':'50000 completed, best49000 and full180 dev evaluation verified',
             'controlled_diagnostic':json.loads((runs[0]/'completion.json').read_text()),
             'confirmation':json.loads((runs[1]/'completion.json').read_text()),
             'independent_clean_scenes':30,'total_forwards':6519,'unit_tests_passed':11,
             'failed_attempt_preserved':str(ROOT/'runs/m4_confirmation_v1'),
             'next_config_prepared_not_executed':str(project/'configs/local_degradation_followup_v1.json'),
             'M5_M6_training_started':False,'sealed_test_used':False,
             'files':{str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path):sha256(path) for path in sorted(set(paths))}}
    target=ROOT/'runs/diagnostic_stage_2026-10-31_receipt.json'
    assert not target.exists()
    write_json(target,receipt)
    with (docs/'Project_State.md').open('a') as f:
        f.write(f'\n## 2026-10-31｜受控诊断本轮归档完成\n\n- 代码commit `{commit}`，工作树干净；11项数据/掩码/场景统计/区域与有符号效应回归通过，真实GPU输入capture/ones/constant/轴等价检查通过。\n- 凭据`{target}`保存配置、基线/manifest及原始结果/图表/报告SHA256；首诊3459+复核3060=6519前向，30独立clean场景，不把head/雨版本/掩码重复当独立样本。\n- 失败输入检查v1目录保留，修正后v2独立运行完成。受控局部退化下一配置已准备但未执行；没有运行M5/M6或封存最终测试。官方SPAD全量核验及MATLAB交叉仍未完成。\n')
    print(target)


if __name__=='__main__':main()
