"""Independent audit from saved rows without importing trainer or decision code."""
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
import shutil
from pathlib import Path

import numpy as np


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def audit(root):
    manifest_path=root.parents[2]/'manifests/rain200l_v1/pairs.jsonl'
    protocol=json.loads((root/'protocol.json').read_text())
    assert sha(manifest_path)==protocol['manifest_sha256']
    dev={}
    allowed=set()
    for line in manifest_path.open():
        r=json.loads(line)
        if r['project_split'] in ('train','dev'): allowed.add(r['sample_id'])
        if r['project_split']=='dev': dev[r['sample_id']]=r['scene_id']
    assert len(dev)==180 and len(allowed)==1800
    scene_keys=sorted(set(dev.values()))
    records=defaultdict(dict)
    train_count=0
    aggregate_repeated=aggregate_uncertain=0
    for folder in sorted((root/'tracks').glob('*/*')):
        rpt=json.loads((folder/'training.json').read_text())
        seed,kind=folder.parent.name,folder.name
        assert rpt['status']=='complete' and rpt['updates']==30000
        assert rpt['contract']['protocol_sha256']==sha(root/'protocol.json')
        tab=root/'sampling'/f'{seed}.npz'
        assert sha(tab)==protocol['sampling_file_sha256'][seed]
        with np.load(tab) as z:
            assert z['table'].shape==(30000,8,5)
            assert hashlib.sha256(z['table'].tobytes()).hexdigest()==rpt['contract']['sampling_sha256']
        vals=Counter()
        for line in (folder/'updates.jsonl').open():
            e=json.loads(line)
            if e['event']=='completed': vals[e['step']]+=1
        assert set(vals)==set(range(1,30001))
        assert sum(vals.values())-30000==rpt['repeated']
        train_count+=30000
        aggregate_repeated+=rpt['repeated']; aggregate_uncertain+=rpt['uncertain_attempts']
        for ep in ('best','final'):
            cp_hash=sha(folder/f'{ep}.pth')
            groups=defaultdict(list); got=set()
            for row in csv.DictReader((folder/f'{ep}_dev.csv').open()):
                sid=row['sample_id']; scene=dev[sid]
                assert sid not in got and row['scene_id']==scene and row['checkpoint_sha256']==cp_hash
                assert row['kind']==kind and row['seed']==seed and row['endpoint']==ep
                step=int(row['checkpoint_update'])
                assert step==30000 if ep=='final' else step%1000==0 and step<=30000
                got.add(sid)
                groups[scene].append([float(row[k]) for k in ('lpips','psnr','ssim','mse')])
            assert got==set(dev) and set(map(len,groups.values()))=={6}
            records[ep][(seed,kind)] = np.array([[math.fsum(col)/6 for col in zip(*groups[s])] for s in scene_keys])
    samples=np.random.default_rng(20261210).integers(0,30,(10000,30))
    weights=np.stack([np.bincount(i,minlength=30)/30 for i in samples])
    declared=json.loads((root/'stage14_paired_contrasts.json').read_text())['contrasts']
    calc={}
    seed_draws={}
    for e,tables in declared.items():
        for s, contrasts in tables.items():
            if s=='cross_seed': continue
            for label, report in contrasts.items():
                k,j=label.split('-')
                x,y=records[e][(s,k)], records[e][(s,j)]
                def compare(m,n):
                    p,q,r,t=m.T; a,b,c,d=n.T
                    return (p-a,100*(a-p)/a,q-b,r-c,t/d-1)
                point=compare(x.mean(0),y.mean(0))
                dist=compare(weights@x,weights@y)
                result=[]
                seed_draws[e,s,label]=(np.array(point),np.array(dist))
                for (name, row),p,z in zip(report.items(),point,dist):
                    # JSON insertion order is part of the output schema.
                    quant=np.quantile(z,[.025,.05,.95,.975,.99]); vals=(p,*quant)
                    assert np.allclose(vals,[row[k] for k in ('point','q025','q05','q95','q975','q99')],rtol=1e-10,atol=1e-12),(e,s,label,name)
                    result.append(vals)
                if e=='final': calc[s,label]=result
        for label, report in tables['cross_seed'].items():
            rows=[seed_draws[e,s,label] for s in ('100','101','102')]
            ps=np.stack([p for p,_ in rows]).mean(0)
            ds=np.stack([d for _,d in rows]).mean(0)
            for p,z,r in zip(ps,ds,report.values()):
                assert np.allclose([p,*np.quantile(z,[.025,.05,.95,.975,.99])],[r[k] for k in ('point','q025','q05','q95','q975','q99')],rtol=1e-10,atol=1e-12)
    def verdict(seed,label,min_lpips,interval):
        lp,gain,ps,ss,ms=calc[seed,label]
        points=(gain[0]>=min_lpips,lp[4]<0,ps[0]>=-.05,ss[0]>=-.0005,ms[0]<=.01)
        return all(points) and (not interval or (ps[2]>-.05 and ss[2]>-.0005 and ms[3]<.01))
    total=verdict('100','M3-M0',1,False)
    inc=verdict('100','M3-M2',.25,False)
    if not total:
        status='partial_component_win_stop_for_audit' if any(verdict('100',k+'-M0',1,False) for k in ('M1','M2')) else 'gate14a_not_met_stop_for_audit'
    else:
        assert ('102','M3-M2') in calc
        checks=[all(verdict(s,k,t,True) for s in ('100','101','102')) for k,t in [('M3-M0',1),('M3-M2',.25)]]
        status='mechanism_screen_complete_stop_for_audit' if checks==[True,True] else 'architecture_only_confirmed' if checks[0] else 'multi_seed_not_confirmed'
    d=json.loads((root/'stage14_decision.json').read_text())
    assert d['status']==status and d['screen_total']==total and d['screen_increment']==inc
    decoded=0
    for path in root.glob('*reads.jsonl'):
        for line in path.open():
            r=json.loads(line)
            if r['access']=='verified_decode':
                assert r['sid'] in allowed
                decoded+=r['pixels_read']
    assert decoded>0
    for path,digest in {**protocol['source_files_sha256'],**protocol['source_inputs_sha256']}.items(): assert sha(Path(path))==digest
    quadrants=defaultdict(list)
    allerr=[]
    for row in csv.DictReader((root/'stage14_quadrant_decomposition.csv').open()):
        assert float(row['reconstruction_error'])<1e-12
        k=(row['seed'],row['kind'],row['sample_id'],row['intervention'])
        quadrants[k].append(float(row['contribution']))
    for (seed,kind,sid,ip),contrib in quadrants.items():
        assert len(contrib)==4 and all(c>=0 for c in contrib)
    direct={(s,k,r['sample_id']):float(r['mse']) for s,k in records['final'] for r in csv.DictReader((root/'tracks'/s/k/'final_dev.csv').open())}
    for (s,k,sid,ip),v in quadrants.items():
        if ip=='none': allerr.append(abs(math.fsum(v)-direct[s,k,sid]))
    assert len(allerr)==len(direct) and max(allerr)<1e-12
    return dict(status='pass',decision=status,retained_updates=train_count,repeated_updates=aggregate_repeated,uncertain_attempts=aggregate_uncertain,reported_quantiles_recomputed=True,decoded_allowed_pixels=decoded,sealed_test_pixels_read=0,
                quadrant_reconstruction_max=max(allerr),disk_free_bytes=shutil.disk_usage(root).free)
