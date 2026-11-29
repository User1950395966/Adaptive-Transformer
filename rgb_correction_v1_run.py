"""Finite E0 -> gated E1 -> E2 execution; never advances past locked stop rules."""
import argparse,traceback
from rgb_correction_v1_core import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--initialize',action='store_true');ap.add_argument('--resume-engineering',action='store_true');args=ap.parse_args();setup(20261129)
    try:
        if args.initialize:train,dev=initialize()
        else:
            _,_,train,dev=load_rows();train=sorted(train,key=lambda r:r['sample_id']);dev=sorted(dev,key=lambda r:r['sample_id'])
            assert args.resume_engineering,'explicit engineering resume required'
            assert (RUN/'protocol.json').exists() and not (RUN/'E0/receipt.json').exists(),'inspect existing state before resuming'
        write_json(RUN/('execution_sources_resumed.json' if args.resume_engineering else 'execution_sources.json'),{'code_commit':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
            'source_hashes':{p.name:sha256(p) for p in Path('.').glob('rgb_correction_v1_*.py')}})
        cache=FullImageCache(train+dev)
        from rgb_correction_v1_e0 import execute
        cal=execute(cache,train,dev)
        from rgb_correction_v1_train import execute_formal
        execute_formal(cache,train,dev,cal)
    except BaseException:
        if RUN.exists():
            p=RUN/'failure_receipts';p.mkdir(exist_ok=True)
            write_json(p/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json'),{'status':'stopped','traceback':traceback.format_exc(),'no_automatic_retry':True})
            state('执行停止回执','- 运行异常已保留完整traceback及现有状态；未自动重试或覆盖。详见本批failure_receipts。')
        raise
if __name__=='__main__':main()
