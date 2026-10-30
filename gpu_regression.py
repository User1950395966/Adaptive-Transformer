"""Pinned trained-weight CUDA path and CPU transfer checks before training."""
import numpy as np
import torch

from capture_attention import capture_attention
from common import ROOT,build_model,load_checkpoint,predict,provenance,write_json


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model=build_model()
    checkpoint=load_checkpoint(model,ROOT/'checkpoints/official/rainStreak_ASTv2_user.pth')
    image=np.random.default_rng(100).integers(0,256,size=(31,35,3),dtype=np.uint8)
    cpu,padding=predict(model,image)
    model.cuda()
    gpu,_=predict(model,image)
    max_diff=float(np.max(np.abs(cpu-gpu)))
    if not np.allclose(cpu,gpu,atol=2e-4,rtol=1e-3):
        raise AssertionError(f'CPU/GPU trained path mismatch: {max_diff}')
    layers=[name for name,m in model.named_modules() if m.__class__.__name__=='Attention']
    records={}
    with capture_attention(model,layers,records):
        observed,_=predict(model,image)
    if not np.array_equal(gpu,observed):
        raise AssertionError('CUDA capture changed output')
    masks={name:torch.ones_like(record['h'],dtype=torch.bool) for name,record in records.items()}
    with capture_attention(model,layers,None,masks=masks,gather=True):
        identity,_=predict(model,image)
    if not np.allclose(gpu,identity,atol=1e-6,rtol=1e-5):
        raise AssertionError('CUDA gather rho=1 identity failed')
    write_json(ROOT/'runs/gpu_regression_2026-10-30.json',
               {**provenance(),'device':'cuda','gpu_name':torch.cuda.get_device_name(0),'checkpoint':checkpoint,
                'cpu_gpu_max_abs_difference':max_diff,'cpu_gpu_tolerance':{'atol':2e-4,'rtol':1e-3},
                'cuda_capture_exact_identity':True,'cuda_gather_rho1_identity':True,'padding':padding,
                'status':'passed','cuda_backend':{'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,
                   'cudnn_tf32':torch.backends.cudnn.allow_tf32,'cudnn_deterministic':torch.backends.cudnn.deterministic}})
    print('GPU inference/capture/gather regressions passed; CPU/GPU max difference',max_diff)


if __name__=='__main__':
    main()
