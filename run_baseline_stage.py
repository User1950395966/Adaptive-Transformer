"""Persistently supervise one authorized baseline and archive phase results."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from common import ROOT,sha256,write_json

STATE=Path('/root/autodl-fs/adaptive_transformer/Project_State.md')


def append(text):
    with STATE.open('a') as f:
        f.write('\n'+text.rstrip()+'\n');f.flush();os.fsync(f.fileno())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'runs/m3_baseline_rain200l_v2_seed100')
    p.add_argument('--resume',type=Path,default=ROOT/'runs/m3_gpu_probe_v2/latest.pth')
    args=p.parse_args()
    run=args.output.resolve()
    supervisor=Path(str(run)+'_supervisor')
    if run.exists() or supervisor.exists():raise FileExistsError('Choose fresh stage directories')
    supervisor.mkdir(parents=True)
    command=[sys.executable,'-u',str(ROOT/'project/train.py'),'--device','cuda',
             '--config',str(ROOT/'project/configs/baseline_rain200l_v2.json'),
             '--resume',str(args.resume),'--output',str(run)]
    child=None;stop={'signal':None}
    def on_signal(signum,frame):
        stop['signal']=signum
        if child is not None and child.poll() is None:child.send_signal(signal.SIGTERM)
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,on_signal)
    started=datetime.now(timezone.utc).isoformat()
    metadata={'supervisor_pid':os.getpid(),'started_utc':started,'command':command,
              'run_directory':str(run),'resume_sha256':sha256(args.resume),
              'training_config_sha256':sha256(ROOT/'project/configs/baseline_rain200l_v2.json')}
    state_file=supervisor/'status.json'
    milestones=set()
    try:
        with (supervisor/'training.log').open('w') as log:
            child=subprocess.Popen(command,cwd=ROOT/'project',stdout=log,stderr=subprocess.STDOUT)
            metadata['training_pid']=child.pid
            write_json(state_file,{**metadata,'status':'training_running'})
            while child.poll() is None:
                for step in (1000,10000,25000,50000):
                    record=run/f'dev_{step}.json'
                    if step not in milestones and record.is_file():
                        dev=json.loads(record.read_text());milestones.add(step)
                        append(f"## GPU基线训练里程碑｜{datetime.now(timezone.utc).isoformat()}\n\n"
                               f"- 受控Rain200L v2 seed100完成第{step}次更新和固定30场景开发验证；RGB PSNR均值 {dev['mean_rgb_float_psnr']:.4f} dB。\n"
                               f"- 记录：`{record}`；当前训练{'即将结束，等待最终180对开发评测' if step==50000 else '继续运行'}。这是开发指标，不是最终测试结果。")
                write_json(state_file,{**metadata,'status':'training_running','last_checked_utc':datetime.now(timezone.utc).isoformat(),
                           'milestones_recorded':sorted(milestones)})
                time.sleep(20)
            code=child.returncode
        completion_file=run/'completion.json'
        completion=json.loads(completion_file.read_text()) if completion_file.is_file() else None
        if code!=0 or completion is None or completion['status']!='planned_updates_complete':
            status='training_stopped' if stop['signal'] else 'training_incomplete_or_failed'
            write_json(state_file,{**metadata,'status':status,'returncode':code,'completion':completion})
            append(f"## GPU基线训练状态｜{datetime.now(timezone.utc).isoformat()}\n\n"
                   f"- 本轮运行状态：{status}，退出码{code}；不标为M3完成。\n"
                   f"- 先检查 `{supervisor/'training.log'}`、`{run/'latest.pth'}` 和完成标记，再选择恢复。")
            return
        eval_output=run/'best_dev_metrics'
        eval_command=[sys.executable,'-u',str(ROOT/'project/evaluate_gpu_dev.py'),
                      '--weights',str(run/'best.pth'),'--output',str(eval_output)]
        write_json(state_file,{**metadata,'status':'training_complete_evaluating_best_dev'})
        with (supervisor/'evaluation.log').open('w') as log:
            child=subprocess.Popen(eval_command,cwd=ROOT/'project',stdout=log,stderr=subprocess.STDOUT)
            child.wait()
        if child.returncode!=0:raise RuntimeError('Final best-checkpoint development metric evaluation failed; inspect evaluation.log')
        results=json.loads((eval_output/'completion.json').read_text())
        mean=results['mean_per_image']
        best_info=json.loads((run/'best_all_dev.json').read_text())
        report=f"""# Rain200L受控基线训练完成

训练于{started}启动，完成状态以运行文件为准。配置v2、seed100、50000更新、FP32且TF32关闭；从30步GPU短测状态继续，固定train/dev场景不变。

best由固定30场景开发面板选择，更新步数{best_info['checkpoint_step']}；对全部180对开发图的连续RGB PSNR/SSIM为{mean['rgb_psnr']:.6f}/{mean['rgb_ssim']:.6f}，Y8 Python移植为{mean['y8_psnr']:.6f}/{mean['y8_ssim']:.6f}。输入图连续RGB PSNR均值为{mean['input_rgb_psnr']:.6f}。

这是单训练种子的本项目受控基线，未使用封存测试，不是官方SPAD训练复现。是否足以支撑机制解释仍需看训练曲线、失败样本及诊断；不因跑完预算宣称收敛或方法提升。

运行目录：`{run}`。完整逐图CSV、场景统计、配置、源码版本、训练日志和best/latest/final均已保留。best SHA256：`{sha256(run/'best.pth')}`。

下一步：M4在独立开发场景上扩展层/head和删除控制，补GT可靠性上界及常数/打乱控制；未满足门槛前不训练复杂方法。官方SPAD版本对应、MATLAB核验及最终测试仍待完成。
"""
        report_path=STATE.parent/'baseline_training_complete_v2_seed100.md';report_path.write_text(report)
        write_json(state_file,{**metadata,'status':'controlled_baseline_budget_and_dev_evaluation_complete',
                   'finished_utc':datetime.now(timezone.utc).isoformat(),'report':str(report_path),
                   'best_sha256':sha256(run/'best.pth'),'dev_metrics':mean})
        append(f"## M3受控基线训练与开发评测完成｜{datetime.now(timezone.utc).isoformat()}\n\n"
               f"- v2 seed100完成50000次更新；best选于第{best_info['checkpoint_step']}步，全180对dev连续RGB PSNR/SSIM {mean['rgb_psnr']:.6f}/{mean['rgb_ssim']:.6f}。\n"
               f"- 报告：`{report_path}`，逐图指标：`{eval_output/'per_image.csv'}`。只声明完成受控训练预算及开发评测，不能直接声明已收敛或机制成立。\n"
               "- M3官方SPAD全结果核验仍待完成；M4扩大诊断、M5–M8待推进。封存测试未使用。")
    except BaseException as error:
        write_json(state_file,{**metadata,'status':'supervisor_error','error':repr(error)})
        append(f"## GPU基线阶段异常｜{datetime.now(timezone.utc).isoformat()}\n\n- 状态保存到 `{state_file}`：{error!r}。先核对进程与checkpoint，不标阶段完成。")
        raise


if __name__=='__main__':main()
