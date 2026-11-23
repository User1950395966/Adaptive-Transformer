"""Initial/final branch gradients from a fixed train patch, without optimizer updates."""
import json,random
import torch
import lpips
from common import write_json,build_model,load_checkpoint
from rpsa_common import load_rows,sample_batch
from rpsa_v3_common import *
from rpsa_v3_adapter import RPSAv3,module_hash
from rpsa_v3_components import VALID,loss_terms,grad_norm


def main():
    setup();_,_,tr,_=load_rows();out=VALID/'gradient_audit';out.mkdir(exist_ok=False)
    write_json(out/'receipt.json',receipt('V4_gradient_audit'))
    x,y=sample_batch(tr,8,128,random.Random(SEED));x=x.cuda();y=y.cuda()
    metric=lpips.LPIPS(net='alex',version='0.1').cuda().eval().requires_grad_(False)
    base=build_model(seed=None).cuda().eval().requires_grad_(False)
    load_checkpoint(base,CHECKPOINT)
    with torch.no_grad():reference=base(x)
    rows=[]
    for cond in ['T1','T2','T3','T4','T5']:
        for endpoint in ['initial','final']:
            m=RPSAv3(cond).cuda().train()
            if endpoint=='final':m.load_state_dict(torch.load(VALID/cond/'final.pth',map_location='cuda',weights_only=False)['state'])
            bh=module_hash(m.backbone_items());nh=module_hash(m.new_items())
            output=m(x)
            tensors=m.adapter.outputs
            for name in ['bg','rain','delta']:
                if tensors[name].requires_grad:tensors[name].retain_grad()
            loss,_=loss_terms(m,x,y,output,metric);loss.backward()
            rec={'condition':cond,'endpoint':endpoint,'loss':float(loss),'new_hash':nh,'backbone_hash':bh,
                 'max_abs_to_frozen_baseline':float((output.detach()-reference).abs().max())}
            if endpoint=='initial':assert rec['max_abs_to_frozen_baseline']<=1e-6
            for name in ['bg','rain','delta']:
                tensor=tensors[name]
                rec[name+'_output_rms']=float(tensor.detach().square().mean().sqrt())
                rec[name+'_gradient_norm']=float(tensor.grad.square().sum().sqrt()) if tensor.grad is not None else 0.
            for name in ['rain','structure','delta','r_head','u_head']:
                rec[name+'_parameter_gradient']=grad_norm(getattr(m.adapter,name).parameters())
            assert module_hash(m.new_items())==nh
            assert module_hash(m.backbone_items())==bh
            rows.append(rec);del m,output,tensors,loss
    csv_write(out/'initial_final_gradients.csv',rows)
    write_json(out/'summary.json',{'optimizer_updates':0,'finite':all(__import__('numpy').isfinite(v) for row in rows for v in row.values() if isinstance(v,(int,float))),
            'sealed_test_used':False})
if __name__=='__main__':main()
