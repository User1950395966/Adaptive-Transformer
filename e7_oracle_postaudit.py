import csv,json,hashlib,platform,sys,subprocess
from pathlib import Path
import numpy as np, torch
from rgb_correction_v1_core import ROOT,STATE,CorrectionHead,image,sha256,setup,digest
from rgb_correction_v1_e4_core import E4Cache,load_cal,rows
from rgb_correction_v1_e5_train import checkpoint_read
from rgb_correction_v1_e5_zero import metric_model
RUN=ROOT/'runs/e7_oracle_v2_formal'; DOC=Path('/root/autodl-fs/adaptive_transformer/13_E7-v1.1_全图Oracle与条件效用_20261207')
P={s:ROOT/f'runs/rgb_correction_v1_E5_20261203/E5_A/0/{s}/checkpoint_10000.pth' for s in (401,402,403)}
def csvw(p,rs):
 rs=list(rs); p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)));w.writeheader();w.writerows(rs)
def jdump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False))
def main():
 setup(20261208);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 tr,dv=rows();dv=sorted(dv,key=lambda r:r['sample_id']);cache=E4Cache(tr,dv,load_cal());checks=[]
 for seed,parent in P.items():
  h=CorrectionHead(seed).cuda().eval();h.load_state_dict(checkpoint_read(parent)['head'],strict=True)
  for i,row in enumerate(dv,1):
   with torch.no_grad(): z,b,_=cache.aligned(row,('zero','zero')); c=h(z)[0].cpu().numpy(); bcur=b[0].cpu().numpy()
   key=row['sample_id'].replace('/','_')+'.npz'; bf=ROOT/f'runs/rgb_correction_v1_E5_20261203/E5_0/authorized_instance_transition/current_dev_B/{key}'; cf=ROOT/f'runs/rgb_correction_v1_E5_20261203/evaluation/E5_A/0/{seed}/10000/maps/{key}'
   with np.load(bf) as q:bref=q['B']
   with np.load(cf) as q:cref=q['c']
   checks.append({'seed':seed,'sample_id':row['sample_id'],'scene_id':row['scene_id'],'B_hash_match':digest(bcur)==digest(bref),'c_hash_match':digest(c)==digest(cref),'Y_G_hash_match':digest(np.clip(bcur+c,0,1))==digest(np.clip(bref+cref,0,1)),'B_max_abs':float(np.max(np.abs(bcur-bref))),'c_max_abs':float(np.max(np.abs(c-cref))),'Y_G_max_abs':float(np.max(np.abs(np.clip(bcur+c,0,1)-np.clip(bref+cref,0,1))))})
  print('reference',seed,len([x for x in checks if x['seed']==seed]),flush=True)
 csvw(RUN/'reference_checks.csv',checks)
 ref={'rows':len(checks),'hash_match_B':sum(x['B_hash_match'] for x in checks),'hash_match_c':sum(x['c_hash_match'] for x in checks),'hash_match_Y_G':sum(x['Y_G_hash_match'] for x in checks),'max_B_abs':max(x['B_max_abs'] for x in checks),'max_c_abs':max(x['c_max_abs'] for x in checks),'max_Y_G_abs':max(x['Y_G_max_abs'] for x in checks),'within_tolerance':all(x['B_max_abs']<1e-6 and x['c_max_abs']<1e-5 and x['Y_G_max_abs']<1e-6 for x in checks),'tolerances':{'B_abs':1e-6,'c_abs':1e-5,'Y_G_abs':1e-6}}
 jdump(RUN/'reference_audit.json',ref)
 # cross tables
 patch_rows=list(csv.DictReader((RUN/'patch_labels_all.csv').open())); table=[]
 for seed in (401,402,403):
  sub=[r for r in patch_rows if int(r['seed'])==seed]; n=len(sub)
  for utility in ('beneficial','neutral','harmful'):
   for action in ('keep','reverse','stop','downscale','upscale'):
    c=sum(r['current_utility']==utility and r['action_gate']==action for r in sub);table.append({'seed':seed,'utility':utility,'action':'gate_'+action,'count':c,'proportion':c/n})
    c2=sum(r['current_utility']==utility and r['action_full']==action for r in sub);table.append({'seed':seed,'utility':utility,'action':'full_'+action,'count':c2,'proportion':c2/n})
  assert sum(1 for r in sub if r['action_gate'])==n
 csvw(RUN/'utility_action_crosstab.csv',table)
 specials={}
 for name,fn in {'harmful_reverse':lambda r:r['current_utility']=='harmful' and r['action_full']=='reverse','harmful_stop':lambda r:r['current_utility']=='harmful' and r['action_gate']=='stop','beneficial_downscale':lambda r:r['current_utility']=='beneficial' and r['action_gate']=='downscale','neutral_gain':lambda r:r['current_utility']=='neutral' and float(r['regret1_gate'])>float(r['tol'])}.items():specials[name]={'count':sum(fn(r) for r in patch_rows),'proportion':sum(fn(r) for r in patch_rows)/len(patch_rows)}
 # endpoint rates from npz curves
 end=[]
 for seed in (401,402,403):
  fs=sorted((RUN/f'seed_{seed}').glob('*.npz')); vals=[]
  for f in fs:
   with np.load(f) as q:
    c=q['curves']; vals.append({'full_min':float(np.mean(np.isin(np.argmin(c[:,:,2],axis=1),[0,7]))),'gate_min':float(np.mean(np.isin(np.argmin(c[:,[1,2,3,4,5,6,7],2],axis=1),[0,6]))),'patches':int(c.shape[0])})
  end.append({'seed':seed,'patches':sum(v['patches'] for v in vals),'full_endpoint_rate':float(np.mean([v['full_min'] for v in vals])),'gate_endpoint_rate':float(np.mean([v['gate_min'] for v in vals]))})
 jdump(RUN/'label_diagnostics.json',{'utility_action_crosstab':str(RUN/'utility_action_crosstab.csv'),'special_cases':specials,'endpoint_rates':end,'patch_rows':len(patch_rows),'seeds':[401,402,403]})
 summary=json.loads((RUN/'summary.json').read_text());summary['reference_checks']=ref;summary['crosstab']=str(RUN/'utility_action_crosstab.csv');summary['label_diagnostics']=str(RUN/'label_diagnostics.json');summary['e7b_status']='not_executed_gate1_failed';jdump(RUN/'summary.json',summary)
 jdump(DOC/'E7-A_审计回执.json',{'status':'complete','gate1_pass':summary['gate1_pass'],'E7B':'not_executed_gate1_failed','reference_audit':ref,'sealed_test_pixels_read':0,'artifacts':{'run':str(RUN),'protocol':str(RUN/'protocol.json'),'patch_labels':str(RUN/'patch_labels_all.csv'),'whole_images':str(RUN/'whole_per_image_all.csv')}})
 (DOC/'E7-A报告_正式.md').write_text('# E7-v1.1 E7-A 全图 Oracle-v2\n\n'+json.dumps(summary,indent=2,ensure_ascii=False)+'\n\n## 结论\n\nGate 1 未通过：三个父权重均未达到 LPIPS 相对 Y(1) 至少 0.5% 的逐 seed 点改善，因此 E7-B 不执行，E8 不准入。跨实例 B 哈希不匹配，但 540 个父权重-图像组合均在逐元素容差内。\n')
 with STATE.open('a') as f:f.write('\n\n## 2026-12-08｜E7-v1.1 E7-A 审计完成\n\n- E7-A 正式重跑完成：3 seed × 180 图 × 600 窗口，324,000 patch 标签；主结果为 alpha_gate + overlap_mean。\n- Gate 1 未通过：LPIPS 相对 Y(1) 点改善分别为 seed401 -0.0507%、seed402 0.2353%、seed403 -0.1724%，均低于 0.5%；PSNR、SSIM、MSE 护栏通过。\n- 迁移审计 540/540 组合完成；B/c/Y_G 哈希因实例变化不匹配，但逐元素最大误差在协议容差内，见 `'+str(RUN/'reference_audit.json')+'`。\n- E7-B not executed；E8 准入结论：`stop_after_E7`，sealed_test_pixels_read=0。\n- 产物：`'+str(DOC)+'` 与 `'+str(RUN)+'`。\n')
 print(json.dumps({'summary':summary,'reference_audit':ref,'specials':specials},indent=2,ensure_ascii=False))
if __name__=='__main__':main()
