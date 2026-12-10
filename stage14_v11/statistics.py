"""Prespecified scene-paired statistics. Training does not import this module."""
import csv
from pathlib import Path

import numpy as np
from common import write_json
from .train import csv_write

SEED = 20261210
N = 10000
FIELDS = ('lpips','psnr','ssim','mse')
SCREEN = [('M0','M_L1'),('M1','M0'),('M2','M0'),('M3','M0'),('M3','M2'),('M3','M_L1')]
CONFIRM = [('M3','M0'),('M3','M2')]
MECHANISMS = [('M3', k) for k in ('M_aux','M3_noCC','M3_noKey','M3_noCond')]+[('M2','M2_dense')]


def scene_matrix(path):
    with Path(path).open() as f:
        rows=list(csv.DictReader(f))
    assert len({r['sample_id'] for r in rows})==len(rows)==180
    groups={}
    for r in rows:
        vals=[float(r[k]) for k in FIELDS]
        assert np.isfinite(vals).all()
        groups.setdefault(r['scene_id'],[]).append(vals)
    assert len(groups)==30 and all(len(g)==6 for g in groups.values())
    keys=tuple(sorted(groups))
    return keys,np.array([np.mean(groups[k],axis=0) for k in keys])


def effects(candidate,reference):
    d=candidate-reference
    return np.stack((d[...,0],-100*d[...,0]/reference[...,0],d[...,1],d[...,2],candidate[...,3]/reference[...,3]-1),axis=-1)


def interval(points,draws):
    return {name:dict(point=float(p),**{q:float(v) for q,v in zip(('q025','q05','q95','q975','q99'),np.quantile(d,[.025,.05,.95,.975,.99]))})
            for name,p,d in zip(('lpips_diff','lpips_gain_pct','psnr_diff','ssim_diff','mse_rel'),points,draws.T)}


def passes(r,threshold,confirm=False):
    ok = r['lpips_gain_pct']['point']>=threshold and r['lpips_diff']['q975']<0 and r['psnr_diff']['point']>=-.05 and r['ssim_diff']['point']>=-.0005 and r['mse_rel']['point']<=.01
    return bool(ok and (not confirm or (r['psnr_diff']['q05']>-.05 and r['ssim_diff']['q05']>-.0005 and r['mse_rel']['q95']<.01)))


def conclude(metrics):
    tables = metrics['final']
    screen=tables['100']
    total=passes(screen['M3-M0'],1)
    increment=passes(screen['M3-M2'],.25)
    d=dict(phase='14-A',screen_total=total,screen_increment=increment,confirm_total=None,confirm_increment=None)
    if not total:
        d['status']='partial_component_win_stop_for_audit' if any(passes(screen[f'{m}-M0'],1) for m in ('M1','M2')) else 'gate14a_not_met_stop_for_audit'
    elif not {'101','102'}.issubset(tables):
        d['status']='proceed_14B'
    else:
        d['phase']='14-B'
        per={s:{'total':passes(tables[s]['M3-M0'],1,True),'increment':passes(tables[s]['M3-M2'],.25,True)} for s in ('100','101','102')}
        d.update(per_seed_confirm=per,confirm_total=all(v['total'] for v in per.values()),confirm_increment=all(v['increment'] for v in per.values()))
        if not d['confirm_total']:
            d['status']='multi_seed_not_confirmed'
        elif not d['confirm_increment']:
            d['status']='architecture_only_confirmed'
        else:
            d['status']='architecture_and_conditioning_confirmed'
            if all(f'{a}-{b}' in screen for a,b in MECHANISMS):
                d.update(phase='14-C',status='mechanism_screen_complete_stop_for_audit')
    return d


def build(root):
    indices=np.random.default_rng(SEED).integers(0,30,(N,30))
    paths={}
    for p in (root/'tracks').glob('*/*/*_dev.csv'):
        seed=p.parent.parent.name
        paths[(seed,p.parent.name,p.name.split('_')[0])]=p
    comparisons={}
    main=[]
    for endpoint in ('final','best'):
        tables={}
        aggregate={}
        for seed in ('100','101','102'):
            matrices={}
            keys=None
            for (s,kind,which),path in sorted(paths.items()):
                if s==seed and which==endpoint:
                    ids, matrix=scene_matrix(path)
                    assert keys is None or ids==keys
                    keys=ids
                    matrices[kind]=matrix
                    main.append(dict(seed=seed,kind=kind,endpoint=endpoint,**dict(zip(FIELDS,matrix.mean(0)))))
            contrasts={}
            for a,b in (SCREEN+MECHANISMS if seed=='100' else CONFIRM):
                if a in matrices and b in matrices:
                    x,y=matrices[a],matrices[b]
                    p=effects(x.mean(0),y.mean(0))
                    bs=effects(x[indices].mean(1),y[indices].mean(1))
                    tag=f'{a}-{b}'
                    contrasts[tag]=interval(p,bs)
                    aggregate.setdefault(tag,[]).append((p,bs))
            if contrasts: tables[seed]=contrasts
        cross={k:interval(np.mean([p for p,_ in v],0),np.mean([x for _,x in v],0)) for k,v in aggregate.items() if len(v)==3}
        comparisons[endpoint]=dict(**tables,cross_seed=cross)
    decision=conclude(comparisons)
    csv_write(root/'stage14_main_metrics.csv',main)
    write_json(root/'stage14_paired_contrasts.json',dict(seed=SEED,resamples=N,contrasts=comparisons))
    write_json(root/'stage14_decision.json',decision)
    return decision
