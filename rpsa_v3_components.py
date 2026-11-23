"""Protocol-correct V4: matched 500 updates, locked six-term loss and interventions."""
import argparse
import json
import math
import random
import time
import traceback
import numpy as np
import torch
import torch.nn.functional as F
import lpips
from common import build_model,load_checkpoint,pad_input,write_json
from rpsa_common import load_rows,sample_batch
from rpsa_v3_common import *
from rpsa_v3_adapter import RPSAv3,module_hash
from metrics import evaluate

VALID=RUN/'V4_valid'


def loss_terms(model,x,y,restored,perceptual):
    aux=model.adapter.outputs
    rgb=F.interpolate(x-y,size=aux['r2'].shape[-2:],mode='area')
    _,unc=residual_target(x,y,config()['targets'])
    unc=F.interpolate(unc,size=aux['u2'].shape[-2:],mode='area')
    py=F.interpolate(restored,size=rgb.shape[-2:],mode='area')
    px=F.interpolate(x,size=rgb.shape[-2:],mode='area')
    edge=.5*(F.l1_loss(restored[...,1:,:]-restored[...,:-1,:],y[...,1:,:]-y[...,:-1,:])+
               F.l1_loss(restored[...,:,1:]-restored[...,:,:-1],y[...,:,1:]-y[...,:,:-1]))
    terms={'clean':F.l1_loss(restored,y),'rain':F.l1_loss(aux['r2'],rgb),
           'unc':F.l1_loss(aux['u2'],unc),'cycle':F.l1_loss(py+aux['r2'],px),
           'edge':edge,'lpips':perceptual(restored.clamp(0,1),y,normalize=True).mean()}
    weights={'clean':1.,'rain':.50,'unc':.10,'cycle':.20,'edge':.05,'lpips':.02}
    return sum(terms[k]*w for k,w in weights.items()),terms


def grad_norm(parameters):
    vals=[p.grad.detach().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(vals).sum().sqrt()) if vals else 0.


def preflight():
    out=VALID/'preflight';out.mkdir(parents=True,exist_ok=False)
    _,_,train,dev=load_rows()
    setup(SEED)
    metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    model=RPSAv3('T2').cuda().train();base=build_model(seed=None).cuda().eval().requires_grad_(False);load_checkpoint(base,CHECKPOINT)
    x,y=sample_batch(train,8,128,random.Random(SEED));x=x.cuda();y=y.cuda()
    model.adapter.collect=True
    restored=model(x)
    with torch.no_grad():baseline=base(x)
    error=float((restored-baseline).abs().max())
    total,terms=loss_terms(model,x,y,restored,metric);total.backward()
    backbone_grads=[n for n,p in model.named_parameters() if ('.attn.' not in n or '.attn.base.' in n) and p.grad is not None]
    # Zero delta means reconstruction cannot reach branch attention at step0,
    # but auxiliary rain/unc/cycle heads already produce finite nonzero gradients.
    params=[p for p in model.parameters() if p.requires_grad]
    newgrad=grad_norm(params)
    heads={n:grad_norm(getattr(model.adapter,n).parameters()) for n in ['delta','rain','structure','r_head','u_head']}
    hashes={}
    for seed in [SEED,SEED+1]:
        probe=RPSAv3('T2',seed=seed)
        hashes[str(seed)]=module_hash(probe.new_items())
    predictor=module_hash(model.adapter.rain.state_dict().items())
    # Restored predicts exactly the reference at step0, using both batch>1
    # and original-size odd-shaped dev inputs.
    model.eval()
    with torch.inference_mode():
        odd,_=pad_input(image(dev[0],'input').cuda())
        odd_diff=float((model(odd)-base(odd)).abs().max())
    checks={'step0_batch8':error<=1e-6,'step0_full_image':odd_diff<=1e-6,'backbone_gradients_absent':not backbone_grads,
            'finite_loss':bool(torch.isfinite(total)),'new_gradient_nonzero':newgrad>0,
            'seed_hashes_differ':len(set(hashes.values()))==2,
            'saved_rain_predictor':predictor==json.loads((OLD/'training.json').read_text())['predictor_final_hash']}
    report={'checks':checks,'judgment':'pass' if all(checks.values()) else 'fail','batch8_max_abs':error,'full_image_max_abs':odd_diff,
            'initial_hashes_by_seed':hashes,'new_gradient_norm':newgrad,'head_gradients':heads,'losses':{k:float(v) for k,v in terms.items()},
            'new_parameters':sum(p.numel() for p in params),'backbone_hash':module_hash(model.backbone_items()),'sealed_test_used':False}
    write_json(out/'summary.json',report);write_json(out/'receipt.json',receipt('V4_preflight'));print(json.dumps(report),flush=True)
    if not all(checks.values()):raise ValueError('V4 preflight failed')


def train(condition):
    assert json.loads((VALID/'preflight/summary.json').read_text())['judgment']=='pass'
    assert json.loads((RUN/'V3/summary.json').read_text())['judgment']=='pass'
    out=VALID/condition;out.mkdir(parents=True,exist_ok=False)
    setup(SEED);_,_,tr,dev=load_rows()
    metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    # Reset seed immediately before explicit construction; every matched arm
    # sees identical initial new parameters and data sequence.
    setup(SEED);model=RPSAv3(condition).cuda().train()
    initial=module_hash(model.new_items());bh=module_hash(model.backbone_items())
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=1e-4,weight_decay=1e-4,betas=(.9,.999))
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=3000)
    rng=random.Random(SEED);logs=[];model.adapter.collect=True
    rec=receipt('V4_'+condition);rec.update({'new_initial_hash':initial,'backbone_initial_hash':bh,'updates':500,'batch':8,'patch':128,
        'optimizer':'AdamW lr=1e-4 wd=1e-4 betas=(0.9,0.999)','clip':.01,'schedule':'cosine T_max=3000 inherited',
        'loss_weights':{'clean':1,'rain':.5,'unc':.1,'cycle':.2,'edge':.05,'lpips':.02},'new_parameters':sum(p.numel() for p in params)})
    write_json(out/'receipt.json',rec)
    torch.save({'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()},out/'rng_initial.pth')
    start=time.monotonic()
    for step in range(1,501):
        x,y=sample_batch(tr,8,128,rng);x=x.cuda();y=y.cuda()
        opt.zero_grad();restored=model(x);loss,terms=loss_terms(model,x,y,restored,metric);loss.backward()
        if not torch.isfinite(loss):raise ValueError('Nonfinite six-term loss')
        grads={n:grad_norm(getattr(model.adapter,n).parameters()) for n in ['delta','rain','structure','r_head','u_head']}
        norm=float(torch.nn.utils.clip_grad_norm_(params,.01))
        if not np.isfinite(norm):raise ValueError('Nonfinite gradient')
        opt.step();sched.step()
        logs.append({'update':step,'lr':opt.param_groups[0]['lr'],'loss':float(loss),**{k:float(v) for k,v in terms.items()},
                     'gradient_before_clip':norm,**{k+'_gradient':v for k,v in grads.items()},
                     **{k:v for k,v in model.adapter.stats.items() if k.endswith('_norm')}})
        if step%100==0:
            csv_write(out/'training.csv',logs)
            print(condition,step,float(loss),flush=True)
    final=module_hash(model.new_items());bf=module_hash(model.backbone_items())
    if bf!=bh:raise ValueError('Frozen backbone changed')
    torch.save({'state':model.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'step':500,
                'new_initial_hash':initial,'new_final_hash':final,'python_rng':random.getstate(),'sample_rng':rng.getstate(),
                'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},out/'final.pth')
    csv_write(out/'training.csv',logs)
    write_json(out/'summary.json',{'status':'complete','updates':500,'new_initial_hash':initial,'new_final_hash':final,
                'backbone_initial_hash':bh,'backbone_final_hash':bf,'elapsed_seconds':time.monotonic()-start,'finite':True,'sealed_test_used':False})


def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['preflight','T1','T2','T3','T4','T5']);args=ap.parse_args()
    setup();VALID.mkdir(exist_ok=True)
    try:
        if args.stage=='preflight':preflight()
        else:train(args.stage)
    except BaseException:
        out=VALID/args.stage;out.mkdir(exist_ok=True)
        write_json(out/'failure.json',{'traceback':traceback.format_exc(),'sealed_test_used':False});raise
if __name__=='__main__':main()
