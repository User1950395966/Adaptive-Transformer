import json, shutil, time, hashlib, subprocess, os
from pathlib import Path
import numpy as np
from .data import RUN, DOC, Data
from .train import setup, metric_net, train

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 setup(); RUN.mkdir(parents=True,exist_ok=True); DOC.mkdir(parents=True,exist_ok=True)
 log=(RUN/'formal_reads.jsonl').open('a'); data=Data(log); data.warm(('train','dev')); net=metric_net('cuda')
 proto=json.load(open(RUN/'protocol.json')); binding={'protocol_sha256':sha(RUN/'protocol.json'),'source_commit':proto['source_commit']}
 kinds=('M2_dense','M_aux','M3_keyOnly','M3_noCC','M3_noCond','M3_noKey')
 for kind in kinds:
  out=RUN/'tracks'/'100'/kind
  if (out/'training.json').exists() and json.load(open(out/'training.json'))['status']=='complete': continue
  with np.load(RUN/'sampling'/'100.npz') as z: tab=z['table']
  r=train(out,kind,100,data,net,tab,8,binding)
  if r['status']!='complete': raise RuntimeError(r)
 json.dump({'status':'15A1_complete','formal_updates':180000,'sealed_test_pixels_read':data.sealed_test_pixels_read,'time':time.strftime('%Y-%m-%dT%H:%M:%S%z')},open(RUN/'progress.json','w'),indent=2)
 log.close()
if __name__=='__main__': main()
