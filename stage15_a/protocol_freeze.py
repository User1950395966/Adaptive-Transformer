import json, hashlib, shutil, subprocess, sys
from pathlib import Path
from .data import RUN,DOC
ROOT=Path('/root/autodl-tmp/adaptive_transformer'); R14=ROOT/'runs/stage14_d3ast_v1_1/verified_rebuild'; text=RUN/'Stage15A_v1.1_机制消融与候选复验执行协议.md'
def h(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 paths={str(p):h(p) for p in [ROOT/'project/stage15_a/model.py',ROOT/'project/stage15_a/data.py',ROOT/'project/stage15_a/train.py',ROOT/'project/stage15_a/preflight.py',ROOT/'project/stage15_a/execute.py',ROOT/'project/stage15_a/stats.py',ROOT/'project/common.py',ROOT/'project/metrics.py']}
 inputs=json.load(open(R14/'protocol.json'))['source_inputs_sha256']
 spec={'version':'Stage15-A-v1.1','date':'2026-12-12','protocol_text_sha256':h(text),'r14_protocol_sha256':h(R14/'protocol.json'),'r14_source_commit':'bdd4292fd082a7404c7bd76cec5948858b362012','upstream_commit':'62f56aacb6fcb3e7f6a8755b693fd5dea609711','manifest_sha256':'c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214','source_files_sha256':paths,'source_inputs_sha256':inputs,'seeds':{'A1':[100],'A2':[101,102]},'formal_updates_A1':180000,'formal_updates_A2_per_seed':30000,'formal_attempt_cap':240000,'sealed_test_pixels_read':0,'bootstrap':{'seed':20261210,'resamples':10000,'unit':'clean_scene'},'main_endpoint':'final','models':['M2_dense','M_aux','M3_keyOnly','M3_noCC','M3_noCond','M3_noKey'],'candidate_pool':['M3_keyOnly','M3_noCC','M3_noCond','M3_noKey'],'status':'frozen_before_formal_endpoints'}
 json.dump(spec,open(RUN/'protocol.json','w'),indent=2); shutil.copy2(RUN/'protocol.json',DOC/'protocol.json'); shutil.copy2(text,DOC/text.name)
 snap=DOC/'源码快照'; snap.mkdir(exist_ok=True)
 for p in [ROOT/'project/stage15_a/model.py',ROOT/'project/stage15_a/data.py',ROOT/'project/stage15_a/train.py',ROOT/'project/stage15_a/preflight.py',ROOT/'project/stage15_a/execute.py',ROOT/'project/stage15_a/stats.py',ROOT/'project/common.py',ROOT/'project/metrics.py']: shutil.copy2(p,snap/p.name)
 print(h(RUN/'protocol.json'))
if __name__=='__main__': main()
