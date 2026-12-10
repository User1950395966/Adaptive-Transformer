"""Run the fixed stage order and publish an auditable report at every boundary."""
import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import time
import traceback

import numpy as np
import torch

from common import ROOT, UPSTREAM, COMMIT, sha256, write_json
from .data import RUN, DOC, MAN_SHA, P1, CAL, REGIONS, Data, STEPS, digest_bytes
from .train import setup, metric_net, train
from .statistics import build

PROJECT=ROOT/'project'
STATE=DOC.parent.parent/'Project_State.md'
MAIN=('M_L1','M0','M1','M2','M3')
CONTROL=('M_aux','M3_noCC','M3_noKey','M3_noCond','M2_dense')


def freeze():
    assert not subprocess.check_output(['git','-C',str(UPSTREAM),'status','--porcelain']).strip()
    check=json.loads((RUN/'stage14_0_preflight.json').read_text())
    assert check['status']=='pass'
    paths=sorted((PROJECT/'stage14_v11').glob('*.py'))+[PROJECT/'common.py',PROJECT/'metrics.py']
    source={str(p):sha256(p) for p in paths}
    preflight_src=json.loads((RUN/'source_manifest.json').read_text())
    for name in ('model.py','data.py','train.py','preflight.py'):
        path=str(PROJECT/'stage14_v11'/name)
        assert source[path]==preflight_src[path],name
    for p in paths:
        assert not subprocess.run(['git','-C',str(PROJECT),'diff','--quiet','HEAD','--',str(p)]).returncode
        subprocess.run(['git','-C',str(PROJECT),'ls-files','--error-unmatch',str(p)], check=True,stdout=subprocess.DEVNULL)
    commit=subprocess.check_output(['git','-C',str(PROJECT),'rev-parse','HEAD'],text=True).strip()
    original=next(DOC.glob('Stage14-v1.1_完整*.md'))
    cal=json.loads(CAL.read_text())
    spec=dict(version='Stage14-v1.1',date='2026-12-10',protocol_text_sha256=sha256(original),source_commit=commit,upstream_commit=COMMIT,
              source_files_sha256=source,source_inputs_sha256={p:preflight_src[p] for p in preflight_src if not p.endswith('.py')},
              manifest_sha256=MAN_SHA,tau_r=json.loads(P1.read_text())['targets']['tau_r'],M0_cal=cal['M0'],P0_cal=cal['P0'],
              region_thresholds=json.loads(REGIONS.read_text())['thresholds'],sealed_test_pixel_limit=0,
              network=dict(dim=48,blocks=[2,4,6],refinement=2,heads=[2,4,8],ffn_expansion=4,bias=False,norm='WithBias',window=8,shift=[0,4],topk=16,relative_index='dy*15+dx',tau_initial=10,gamma_initial=2,output_padding='common.pad_input'),
              loss=dict(l1=1,fft=.05,lpips=.05,clean=.02,smooth_l1_beta=.05,lpips_model='alex v0.1 normalize=True'),
              training=dict(steps=STEPS,batch=8,micro=check['micro'],patch=128,lr=.0003,adamw_betas=[.9,.999],weight_decay=.0001,cosine_min=1e-6,clip=.01,checkpoint_steps=500,panel_steps=1000),
              axes=dict(main=MAIN,confirm=('M0','M2','M3'),mechanism=CONTROL,seeds=(100,101,102)),
              decision=dict(bootstrap=dict(seed=20261210,replicates=10000,unit='clean_scene'),A=dict(total_lpips_pct=1,conditional_lpips_pct=.25,lpips_upper_q=.975,min_psnr_db=-.05,min_ssim=-.0005,max_mse_rel=.01),B=dict(each_seed=True,one_sided_pixel_noninferiority=True),C=dict(corrected_upper_q=.99)),
              sampling_file_sha256={str(s):sha256(RUN/'sampling'/f'{s}.npz') for s in (100,101,102)},
              audit_notes=['legacy pilot and attempted runs retained outside this directory','file-byte differences accepted only for unchanged decoded RGB verified independently'])
    p=RUN/'protocol.json'
    if p.exists():
        if json.loads(p.read_text())!=json.loads(json.dumps(spec)):
            raise ValueError('Immutable formal protocol changed')
    else:
        shutil.copy2(original,RUN/original.name)
        write_json(p,spec)
    for k in ('protocol.json','environment.json','source_manifest.json','stage14_0_preflight.json'):
        shutil.copy2(RUN/k,DOC/k)
    snap=DOC/'源码快照';snap.mkdir(exist_ok=True)
    for p in paths:shutil.copy2(p,snap/p.name)
    return spec


def status(state,**fields):
    report=dict(status=state,time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**fields)
    write_json(RUN/'progress.json',report)
    write_json(DOC/'progress.json',report)


def append_state(text):
    with STATE.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.write('\n'+text+'\n')


def deliver(spec,d,audit):
    for name in ('stage14_main_metrics.csv','stage14_paired_contrasts.json','stage14_quadrant_decomposition.csv',
                 'stage14_attention_diagnostics.json','stage14_decision.json','independent_audit.json','diagnostic_protocol.json'):
        shutil.copy2(RUN/name,DOC/name)
    metrics=json.loads((RUN/'stage14_paired_contrasts.json').read_text())['contrasts']['final']
    eff = {s:{k:{'lpips_pct':g['lpips_gain_pct']['point'],'lpips_ci_upper':g['lpips_diff']['q975']} for k,g in v.items() if k in ('M3-M0','M3-M2')} for s,v in metrics.items() if s.isdigit()}
    index=[]
    for p in sorted(RUN.rglob('*')):
        if p.is_file(): index.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha256(p)))
    write_json(DOC/'artifact_index.json',index)
    hs=sha256(RUN/'protocol.json')
    report=(f'# Stage 14-v1.1 D3-AST 执行报告\n\n协议 SHA256：`{hs}`；阶段：`{d["phase"]}`；状态：`{d["status"]}`。\n\n'
            f'正式保留更新：{audit["retained_updates"]:,}；封存测试像素读取：{audit["sealed_test_pixels_read"]}。工程验收和独立验收均通过。\n\n'
            f'终点效应：`{json.dumps(eff,ensure_ascii=False)}`。单种子筛选、多种子确认和机制消融的通过范围以裁决表为准。\n\n'
            f'早期运行的实现偏差已单列，未用于正式比较。数据盘：`{RUN}`。\n')
    (DOC/'Stage14_D3AST执行报告_20261210.md').write_text(report)
    assert sum(p.stat().st_size for p in DOC.parent.rglob('*') if p.is_file())<30_000_000
    append_state(f'## {time.strftime("%Y-%m-%d")}｜Stage 14-v1.1 修正版交付\n\n{report}')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--freeze-only',action='store_true')
    a=ap.parse_args()
    with (RUN/'pipeline.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=freeze()
        if a.freeze_only:return
        setup()
        if not torch.cuda.is_available():
            status('awaiting_gpu');return
        net=metric_net('cuda')
        binding=dict(protocol_sha256=sha256(RUN/'protocol.json'),source_commit=spec['source_commit'])
        status('warming_verified_train_dev',**binding)
        try:
            with (RUN/'formal_reads.jsonl').open('a') as f:
                data=Data(f)
                size=data.warm(('train','dev'))
                write_json(RUN/'formal_data_verification.json',dict(decoded_ram_bytes=size,migrations=data.migrations,sealed_test_pixels_read=data.sealed_test_pixels_read))
                def group(seed,kinds,phase):
                    path=RUN/'sampling'/f'{seed}.npz'
                    assert sha256(path)==spec['sampling_file_sha256'][str(seed)]
                    with np.load(path) as file:
                        tab=file['table'];assert np.array_equal(file['sample_ids'],data.train)
                    pixels={str(i):[digest_bytes(t.numpy().tobytes()) for t in data.batch(tab[i],device='cpu')] for i in (0,999,29999)}
                    p=RUN/'sampling'/f'{seed}_pixel_hashes.json'
                    if p.exists():
                        assert json.loads(p.read_text())==pixels
                    else:
                        write_json(p,pixels)
                    for kind in kinds:
                        out=RUN/'tracks'/str(seed)/kind
                        if (out/'training.json').exists() and json.loads((out/'training.json').read_text())['status']=='complete':continue
                        if shutil.disk_usage(RUN).free<5*2**30+4*max(p['checkpoint_bytes'] for p in json.loads((RUN/'stage14_0_preflight.json').read_text())['probe'].values()):
                            raise OSError('data volume below required reserve')
                        status('training',phase=phase,seed=seed,model=kind,**binding)
                        r=train(out,kind,seed,data,net,tab,spec['training']['micro'],binding)
                        if r['status']!='complete':
                            status('interrupted',phase=phase,seed=seed,model=kind,updates=r['updates'],**binding)
                            return False
                    return True
                if not group(100,MAIN,'14-A'):return
                d=build(RUN)
                status(d['status'],phase=d['phase'],**binding)
                if d['screen_total']:
                    for seed in (101,102):
                        if not group(seed,('M0','M2','M3'),'14-B'):return
                    d=build(RUN)
                    status(d['status'],phase=d['phase'],**binding)
                    if d['confirm_total'] and d['confirm_increment']:
                        if not group(100,CONTROL,'14-C'):return
                        d=build(RUN)
                status('diagnostics',decision=d,**binding)
                from .diagnose import run
                run(RUN,data,net)
            from .recheck import audit
            independent=audit(RUN)
            write_json(RUN/'independent_audit.json',independent)
            deliver(spec,d,independent)
            status(d['status'],phase=d['phase'],**binding)
        except BaseException as error:
            status('engineering_failure',error=repr(error),**binding)
            traceback.print_exc()
            raise


if __name__=='__main__':
    main()
