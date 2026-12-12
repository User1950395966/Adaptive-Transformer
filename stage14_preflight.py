import json,hashlib,platform,subprocess,sys,time,os
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F
from common import ROOT,sha256
from stage14_d3ast import make_models, D3Attention, _window
RUN=ROOT/'runs/stage14_d3ast_v1_1'; DOC=Path('/root/autodl-fs/adaptive_transformer/14_D3AST_端到端机制验证_20261210')
MAN=ROOT/'manifests/rain200l_v1/pairs.jsonl'; P1=ROOT/'runs/rpsa_v2_20261117/P1_corrected/config.json'; UP=ROOT/'repos/ASTv2'
def digest(x): return hashlib.sha256(np.ascontiguousarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x).tobytes()).hexdigest()
def jdump(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False))
def main():
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.set_num_threads(2); torch.manual_seed(20261210)
 RUN.mkdir(parents=True,exist_ok=True); DOC.mkdir(parents=True,exist_ok=True)
 rows=[json.loads(x) for x in MAN.read_text().splitlines()]; train=[r for r in rows if r['project_split']=='train']; dev=[r for r in rows if r['project_split']=='dev']; assert len(train)==1620 and len(dev)==180
 assert sha256(MAN)=='c966ffbbc273e23253527268c67d85115bedd2f03423935a64131ea60fa51214'
 env={'date':'2026-12-10','python':sys.version,'executable':sys.executable,'torch':torch.__version__,'numpy':np.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'driver':'595.71.05','cudnn':torch.backends.cudnn.version(),'tf32_matmul':torch.backends.cuda.matmul.allow_tf32,'tf32_cudnn':torch.backends.cudnn.allow_tf32,'deterministic':torch.backends.cudnn.deterministic,'upstream_commit':subprocess.check_output(['git','-C',str(UP),'rev-parse','HEAD'],text=True).strip(),'upstream_dirty':bool(subprocess.check_output(['git','-C',str(UP),'status','--porcelain'],text=True).strip()),'disk_free_tmp':os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize,'disk_free_fs':os.statvfs('/root/autodl-fs').f_bavail*os.statvfs('/root/autodl-fs').f_frsize}
 jdump(RUN/'environment.json',env)
 source={'manifest':sha256(MAN),'p1_config':sha256(P1),'upstream_arch':sha256(UP/'basicsr/models/archs/ASTv2_arch.py'),'upstream_config':sha256(UP/'Deraining/Options/Deraining_ASTv2_spad.yml'),'base_checkpoint':sha256(ROOT/'runs/m3_baseline_rain200l_v2_seed100/best.pth'),'lpips_weight':sha256(Path('/root/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth'))}
 jdump(RUN/'source_manifest.json',source)
 # Keep only one full model on the GPU at a time. Five AST-v2 copies exceed
 # available memory during large-shape preflight and are unnecessary here.
 x=torch.rand(1,3,128,128,device='cuda'); checks={}; outputs={}
 for kind in ('M_L1','M0','M1','M2','M3'):
  model=make_models(100)[kind].cuda().eval()
  with torch.no_grad(): outputs[kind]=model(x).detach().cpu()
  checks[f'{kind}_finite']=bool(torch.isfinite(outputs[kind]).all())
  checks[f'{kind}_shape']=tuple(outputs[kind].shape)==tuple(x.shape)
  del model
  torch.cuda.empty_cache()
 checks['finite']=all(checks[f'{k}_finite'] for k in ('M_L1','M0','M1','M2','M3'))
 checks['shape']=all(checks[f'{k}_shape'] for k in ('M_L1','M0','M1','M2','M3'))
 checks['M_L1_M0_initial_equal']=float((outputs['M_L1']-outputs['M0']).abs().max())<1e-6
 checks['M0_M2_initial_equal']=float((outputs['M0']-outputs['M2']).abs().max())<1e-6
 checks['M1_initial_vs_M0']=float((outputs['M1']-outputs['M0']).abs().max())
 checks['M3_initial_vs_M0']=float((outputs['M3']-outputs['M0']).abs().max())
 shape_checks={}
 for kind in ('M0','M1','M2','M3'):
  model=make_models(100)[kind].cuda().eval()
  for h,w in [(128,128),(321,481),(481,321),(17,19)]:
   z=torch.rand(1,3,h,w,device='cuda')
   with torch.no_grad(): y=model(z)
   shape_checks[f'{kind}:{h}x{w}']=bool(y.shape[-2:]==(h,w) and torch.isfinite(y).all())
   del z,y
  del model
  torch.cuda.empty_cache()
 checks['shape_roundtrip']=all(shape_checks.values())
 # CC unit checks: constant w=1 must match original attention at same copied weights.
 pair=make_models(100)
 base=pair['M0'].base.decoder_level3[0].attn.cuda(); cc=pair['M1'].base.decoder_level3[0].attn.cuda(); u=torch.randn(1,192,16,16,device='cuda')
 with torch.no_grad():
  cc.clean_gate=None; a=base(u); b=cc._channel(u,None)
 checks['CC_copy_equivalence']=float((a-b).abs().max())<1e-6
 del pair,base,cc,u,a,b
 torch.cuda.empty_cache()
 # Spatial mask and gradient checks on a representative block.
 probe=make_models(100)['M2'].cuda().train(); sp=probe.base.decoder_level3[1].attn; zz=torch.randn(2,192,17,19,device='cuda',requires_grad=True); out,aux=sp._spatial(zz,torch.zeros(2,1,17,19,device='cuda')); loss=out.square().mean(); loss.backward(); checks['spatial_finite']=bool(torch.isfinite(out).all() and torch.isfinite(zz.grad).all()); checks['illegal_key_count']=int(sp.last_illegal); checks['spatial_grad_finite']=all(p.grad is None or torch.isfinite(p.grad).all().item() for p in sp.parameters()); del probe,zz,out,aux,loss; torch.cuda.empty_cache()
 # Full model backward and LPIPS gradient reachability is checked later by GPU probe.
 count_models=make_models(100)
 counts={k:sum(p.numel() for p in m.parameters()) for k,m in count_models.items()}
 modules={k:sum(1 for n,_ in m.named_modules() if n.endswith('attn')) for k,m in count_models.items()}
 del count_models
 jdump(RUN/'stage14_0_preflight.json',{'status':'pass' if checks['finite'] and checks['shape'] and checks['shape_roundtrip'] and checks['illegal_key_count']==0 and checks['spatial_grad_finite'] and checks['CC_copy_equivalence'] else 'fail','checks':checks,'shape_checks':shape_checks,'parameter_counts':counts,'module_counts':modules,'sealed_test_pixels_read':0,'note':'M1/M3 initial output differences are reported because protocol zero pw2 initialization implies w=0.5; no hidden correction applied'})
 jdump(DOC/'stage14_0_preflight.json',json.loads((RUN/'stage14_0_preflight.json').read_text()))
 print(json.dumps(checks,indent=2),flush=True)
main()
