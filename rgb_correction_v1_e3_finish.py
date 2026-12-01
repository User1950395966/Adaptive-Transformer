"""Wait for finite E3 computation, then independently review and archive without training."""
import os,subprocess,sys,time,traceback,json,hashlib,shutil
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
    for script,log in [('rgb_correction_v1_e3_control_regions.py','control_regions.log'),('rgb_correction_v1_e3_review.py','independent_review.log'),('rgb_correction_v1_e3_archive.py','archive_execution.log')]:
        with (RUN/log).open('w') as out:
            subprocess.run([sys.executable,script],env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    print('E3_FINAL_REVIEW_AND_ARCHIVE_COMPLETE',flush=True)
    # All redirected logs are now stable, including this script's last print.
    index=json.loads((RUN/'evidence_index.json').read_text())
    def sha(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
        return h.hexdigest()
    for r in index['files']:
        if r['path'] in ['finishing.log','archive_execution.log']:
            p=RUN/r['path'];r.update(bytes=p.stat().st_size,sha256=sha(p))
    write_json(RUN/'evidence_index.json',index)
    for r in index['files']:
        p=RUN/r['path'];assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],r['path']
    doc=Path('/autodl-fs/data/adaptive_transformer/11_RGB校正_v1/E3_先验增量_20261129/证据快照')
    shutil.copy2(RUN/'evidence_index.json',doc/'evidence_index.json')
    write_json(doc/'archive_integrity_verification.json',{'status':'pass','files_SHA256_verified':len(index['files']),'evidence_index_sha256':sha(RUN/'evidence_index.json'),'extra_optimizer_updates':0})
if __name__=='__main__':
    try:main()
    except BaseException:
        write_json(RUN/'finishing_failure.json',{'traceback':traceback.format_exc(),'optimizer_updates':0});raise
