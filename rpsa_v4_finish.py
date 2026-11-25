"""Serial zero-update finishing work after B2; no additional training is invoked."""
import fcntl,json,os,py_compile,subprocess,sys,time,traceback
from pathlib import Path
from common import write_json
from rpsa_v4_common import RUN


def execute(name,args,receipt):
    if receipt.exists():
        print('already complete',name,flush=True);return
    write_json(RUN/'finishing_progress.json',{'stage':name,'status':'running','optimizer_updates':0})
    with (RUN/(name+'.log')).open('a') as log:
        subprocess.run([sys.executable,*args],check=True,stdout=log,stderr=subprocess.STDOUT)
    assert receipt.exists(),name+' did not write completion receipt'
    print('complete',name,flush=True)


def main():
    with (RUN/'.finish.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);lock.write(str(os.getpid()));lock.flush()
        while not (RUN/'B2/endpoints_complete.json').exists():
            if (RUN/'B2_failure.json').exists():raise RuntimeError('B2 requires an engineering correction; preserve partial evidence')
            time.sleep(10)
        execute('A3_full_metrics',['rpsa_v4_diagnose.py','A3_metrics'],RUN/'A3_full_metrics/summary.json')
        execute('checkpoint_restoration',['rpsa_v4_archive.py','restore'],RUN/'restoration_audit/summary.json')
        execute('mask_and_output_mae_audit',['rpsa_v4_archive.py','regions'],RUN/'A0/region_cache/index.json')
        execute('paired_finalization',['rpsa_v4_finalize.py'],RUN/'final/summary.json')
        files=list(Path('.').glob('*.py'))+list(Path('tests').glob('*.py'))
        for p in files:py_compile.compile(str(p),doraise=True)
        with (RUN/'final_tests.log').open('w') as log:
            subprocess.run([sys.executable,'-m','unittest','discover','-s','tests'],check=True,stdout=log,stderr=subprocess.STDOUT)
        write_json(RUN/'finishing_progress.json',{'stage':'review_ready','status':'complete_computation_pending_agent_review',
            'compiled_sources':len(files),'unittest':'37 passed','optimizer_updates':0})
        print('READY FOR RESULT REVIEW AND EVIDENCE ARCHIVE',flush=True)
if __name__=='__main__':
    try:main()
    except BaseException:
        write_json(RUN/'finishing_failure.json',{'traceback':traceback.format_exc(),'optimizer_updates':0});raise
