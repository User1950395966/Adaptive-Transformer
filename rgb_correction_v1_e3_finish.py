"""Wait for finite E3 computation, then independently review and archive without training."""
import os,subprocess,sys,time,traceback
from pathlib import Path
from common import write_json
RUN=Path('/root/autodl-tmp/adaptive_transformer/runs/rgb_correction_v1_E3_20261129')
def main():
    parentpid=int(sys.argv[1])
    while True:
        if (RUN/'summary.json').exists():break
        try:os.kill(parentpid,0)
        except ProcessLookupError:raise RuntimeError('Computation driver ended before final summary; preserved logs require engineering review')
        time.sleep(15)
    env=os.environ.copy();env.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    for script,log in [('rgb_correction_v1_e3_review.py','independent_review.log'),('rgb_correction_v1_e3_archive.py','archive_execution.log')]:
        with (RUN/log).open('w') as out:
            subprocess.run([sys.executable,script],env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    print('E3_FINAL_REVIEW_AND_ARCHIVE_COMPLETE',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:
        write_json(RUN/'finishing_failure.json',{'traceback':traceback.format_exc(),'optimizer_updates':0});raise
