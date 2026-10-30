"""Read-only summary of the active supervised controlled baseline."""
import argparse
import json
import os
from pathlib import Path

from common import ROOT


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def alive(pid):
    if not pid:return False
    try:os.kill(pid,0)
    except ProcessLookupError:return False
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,default=ROOT/'runs/m3_baseline_rain200l_v2_seed100')
    args=p.parse_args();run=args.run
    supervisor=read(Path(str(run)+'_supervisor')/'status.json')
    progress=read(run/'progress.json')
    checks=sorted(run.glob('dev_*.json'),key=lambda p:int(p.stem.rsplit('_',1)[1]))
    last=read(checks[-1]) if checks else None
    seconds=progress.get('recent_update_seconds_median')
    step=progress.get('last_update',progress.get('total_updates',30))
    completion=read(run/'completion.json')
    result={'supervisor_state':supervisor.get('status','not_started'),
            'supervisor_alive':alive(supervisor.get('supervisor_pid')),
            'trainer_alive':alive(supervisor.get('training_pid')),
            'progress':progress,'latest_validation_file':str(checks[-1]) if checks else None,
            'latest_30_scene_dev_rgb_psnr':last.get('mean_rgb_float_psnr') if last else None,
            'update_compute_remaining_hours':(50000-step)*seconds/3600 if seconds else None,
            'eta_limits':'compute estimate only; validation, checkpointing, CPU metrics and rate changes extra',
            'completion':completion.get('status'), 'run_directory':str(run)}
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
