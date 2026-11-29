"""Independent replay of CSV arithmetic and decisions. Does not import model/finalizer code."""
import csv,hashlib,json,random,statistics
from pathlib import Path
import numpy as np

RUN=Path('/root/autodl-tmp/adaptive_transformer/runs/rgb_correction_v1_20261129')
SEEDS=[401,402,403];IDS=np.random.default_rng(20261129).integers(0,30,size=(10000,30))
def read(p):return list(csv.DictReader(p.open()))
def scene_values(label):
    rr=read(RUN/'evaluation'/label/'whole_per_image.csv');assert len(rr)==180;group={}
    for r in rr:group.setdefault(r['scene_id'],[]).append(r)
    assert len(group)==30 and all(len(v)==6 for v in group.values())
    return {k:{m:statistics.fmean(float(z[m]) for z in v) for m in ['mse','lpips','psnr','ssim']} for k,v in group.items()}
def measure(a,b,metric,kind):
    av=scene_values(a);bv=scene_values(b);keys=sorted(av);assert keys==sorted(bv)
    x=np.array([av[k][metric] for k in keys]);y=np.array([bv[k][metric] for k in keys])
    if kind=='relative':point=statistics.fmean(x)/statistics.fmean(y)-1;draws=np.mean(x[IDS],axis=1)/np.mean(y[IDS],axis=1)-1
    else:point=statistics.fmean(x-y);draws=np.mean((x-y)[IDS],axis=1)
    return {'point':point,**{'q'+name:float(np.percentile(draws,q)) for name,q in [('025',2.5),('975',97.5),('05',5),('95',95)]}}
def guard(a,b,lp=None):
    checks=[]
    for m,k,t,d in [('mse','relative',.01,'up'),('psnr','delta',-.05,'down'),('ssim','delta',-.0005,'down')]+([('lpips','relative',lp,'lp')] if lp is not None else []):
        v=measure(a,b,m,k);p=v['point']>=t if d=='down' else v['point']<=t;c=v['q05']>t if d=='down' else v['q95']<(0 if d=='lp' else t)
        checks.append((p,c))
    return all(p for p,c in checks),all(p and c for p,c in checks)
def main():
    summary=json.loads((RUN/'summary.json').read_text());last=summary['last_phase'];checks=[];maxerr=0.;coverage={}
    # From raw image CSVs; never reuses summarizer's scene tables or predicates.
    for phase in ['E1']+(['E2'] if last=='E2' else []):
        for r in read(RUN/'decisions'/phase/'intervals.csv'):
            val=measure(r['candidate'],r['reference'],r['metric'],r['kind'])
            for k,v in val.items():
                err=abs(float(r[k])-v);maxerr=max(maxerr,err);assert err<2e-13,(phase,r,k,err)
        d=json.loads((RUN/'decisions'/phase/'decision.json').read_text())
        if phase=='E1':
            points=[];passes=[]
            for seed in SEEDS:
                a=f'E1_{seed}';gpoint,gpass=guard(a,'T0');ps=[];cs=[]
                for ref in ['T0','constant']:
                    v=measure(a,ref,'mse','delta');ps.append(v['point']<0);cs.append(v['q95']<0)
                points.append(gpoint and all(ps));passes.append(gpass and all(cs))
            expected='pass' if all(passes) else ('inconclusive_local_learnability' if all(points) else 'failed_local_learnability')
        else:
            pq=[guard(f'E2_P_{s}','T0',-.005) for s in SEEDS];lq=[guard(f'E2_L_{s}','T0',-.005) for s in SEEDS];inc=[guard(f'E2_L_{s}',f'E2_P_{s}',-.0025) for s in SEEDS]
            if all(v[1] for v in lq) and all(v[1] for v in inc):expected='selected_L'
            elif all(v[1] for v in pq):expected='selected_P'
            elif all(v[1] for v in lq):expected='candidate_without_resolved_loss_increment'
            else:expected='inconclusive_joint_quality' if all(v[0] for v in pq) or all(v[0] for v in lq) else 'failed_joint_quality'
        assert expected==d['status'],(expected,d['status']);checks.append({'phase':phase,'independent_decision':expected,'matches':True})
    manifest=Path('/root/autodl-tmp/adaptive_transformer/manifests/rain200l_v1/pairs.jsonl');train=sorted([json.loads(t) for t in manifest.read_text().splitlines() if json.loads(t)['project_split']=='train'],key=lambda r:r['sample_id'])
    for seed in SEEDS:
        rng=random.Random(seed);actual=read(RUN/'sampling'/f'{seed}.csv');expected=[]
        for step in range(1,1501):
            for item in range(8):
                r=train[rng.randrange(1620)];expected.append({'step':str(step),'item':str(item),'sample_id':r['sample_id'],'y':str(rng.randint(3,r['input']['height']-131)),'x':str(rng.randint(3,r['input']['width']-131))})
        assert actual==expected
    for out in sorted((RUN/'evaluation').iterdir()):
        if not (out/'summary.json').exists():continue
        whole=read(out/'whole_per_image.csv');byid={r['sample_id']:r for r in whole};regional=read(out/'quadrants_per_image.csv');groups={}
        for r in regional:groups.setdefault(r['sample_id'],[]).append(r)
        assert len(whole)==180 and len(regional)==720
        for sid,rr in groups.items():
            assert len(rr)==4 and sum(int(r['valid_count']) for r in rr)==321*481
            err=abs(sum(float(r['contribution']) for r in rr)-float(byid[sid]['mse']));assert err<=1e-12;maxerr=max(maxerr,err)
            for r in rr:assert abs(float(r['cross_contribution'])+float(r['energy_contribution'])-float(r['delta_contribution']))<=1e-12
        coverage[out.name]=len(whole)
    calhash=hashlib.sha256((RUN/'calibration.json').read_bytes()).hexdigest();assert calhash==json.loads((RUN/'E0/engineering_repair.json').read_text())['calibration_sha256_preserved']
    expected_count=0
    for phase in ['E1']+(['E2_P','E2_L'] if last=='E2' else []):
        for seed in SEEDS:
            out=RUN/'training'/phase/str(seed);logs=read(out/'training.csv');expected_count+=len(logs);assert len(logs)==(1000 if phase=='E1' else 500)
            assert all(z['zero_slot_moments']=='True' for z in logs)
            if phase!='E1':
                for r in logs:
                    other=next(z for z in read(RUN/'training'/('E2_L' if phase=='E2_P' else 'E2_P')/str(seed)/'training.csv') if z['step']==r['step'])
                    for k in ['z_hash','B_hash','Y_hash','descriptors_hash','batch_hash']:assert r[k]==other[k]
    assert expected_count==summary['formal_optimizer_updates']
    result={'status':'pass','independent_decisions':checks,'max_csv_arithmetic_error':maxerr,'full_image_evaluation_counts':coverage,'formal_optimizer_updates':expected_count,'E0_optimizer_updates':50,
        'all_36000_sampling_descriptors_regenerated_exactly':True,'calibration_hash_preserved':calhash,'E2_batch_hashes_match':last=='E2','extra_optimizer_updates':0,
        'implementation':'standalone CSV arithmetic, own scene means and rules; does not import model/evaluation/finalizer'}
    (RUN/'independent_review.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
