import csv,json
from pathlib import Path
import numpy as np
run=Path('/root/autodl-tmp/adaptive_transformer/runs/e7_oracle_v2_formal')
A=np.array([0,.25,.5,.75,1,1.25,1.5],np.float32)
rows=list(csv.DictReader((run/'patch_labels_all.csv').open()))
idx=0; mism=0; maxerr=0.; bad=0
for seed in (401,402,403):
 for f in sorted((run/f'seed_{seed}').glob('*.npz')):
  with np.load(f) as q:
   c=q['curves']; ag=q['alpha_gate']; sid=str(q['sample_id'])
  gate=c[:,[1,2,3,4,5,6,7],2]; mins=gate.min(1); choices=[]
  for v in gate:
   ids=np.flatnonzero(v<=v.min()+1e-12); choices.append(sorted(ids,key=lambda i:(abs(float(A[i])-1),float(A[i])))[0])
  choices=np.asarray(choices); j0=c[:,1,2]; j1=c[:,5,2]; reg=j1-gate[np.arange(len(gate)),choices]; tol=np.maximum(1e-7,.01*j0)
  sub=[r for r in rows if int(r['seed'])==seed and r['sample_id']==sid]
  assert len(sub)==len(reg)
  for r,rr,tt,ch in zip(sub,reg,tol,choices):
   maxerr=max(maxerr,abs(float(r['regret1_gate'])-float(rr)))
   if abs(float(r['regret1_gate'])-float(rr))>1e-6 or abs(float(r['alpha_gate'])-float(A[ch]))>1e-6:mism+=1
   bad += int((A[ch]<1) and (rr>tt))
print(json.dumps({'rows':len(rows),'mismatches':mism,'max_regret_abs_error':maxerr,'bad_gate_count':bad,'pass':mism==0 and maxerr<1e-6},indent=2))
(run/'independent_recheck.json').write_text(json.dumps({'rows':len(rows),'mismatches':mism,'max_regret_abs_error':maxerr,'bad_gate_count':bad,'pass':mism==0 and maxerr<1e-6},indent=2))
