import unittest
import numpy as np
import torch
import torch.nn.functional as F
from rpsa_v4_model import QueryHead, cycle_loss
from rpsa_v4_common import valid_grid,quadrants,quadrant_rows,residual_rows

class QueryContracts(unittest.TestCase):
    def test_gate_init_and_detached_inputs(self):
        head=QueryHead();self.assertEqual(sum(p.numel() for p in head.parameters()),1635)
        x=torch.rand(2,96,8,16,requires_grad=True);r=torch.rand(2,1,8,16,requires_grad=True);s=r.clone()
        self.assertTrue(torch.equal(head(x,r,s),torch.ones(2,3,8,16)))
        with torch.no_grad():head.last.weight.normal_()
        head(x,r,s).sum().backward();self.assertIsNone(x.grad);self.assertIsNone(r.grad)
        self.assertTrue(((head(x,r,s)>=.5)&(head(x,r,s)<=1.5)).all())
    def test_cycle_cut_forward_same_correct_gradient(self):
        y=torch.rand(2,3,16,24,requires_grad=True);r=torch.rand(2,3,8,12,requires_grad=True);x=torch.rand_like(y)
        a=cycle_loss(y,r,x);b=cycle_loss(y,r,x,True);self.assertTrue(torch.equal(a,b))
        gy,gr=torch.autograd.grad(b,[y,r],allow_unused=True);self.assertIsNone(gy);self.assertGreater(float(gr.abs().sum()),0)
    def test_odd_coordinate_validity_and_quad_partition(self):
        for h,w in [(321,481),(481,321),(128,128),(320,480)]:
            hp=h+(-h)%8;wp=w+(-w)%8;v=valid_grid(h,w,(hp,wp),(hp//2,wp//2))
            self.assertEqual(int(v.sum()),(h//2)*(w//2))
            r=torch.ones_like(v.float());s=r.clone();threshold={'t_Rf':1,'t_Sf':1}
            m=quadrants(r,s,v,threshold,True);self.assertTrue(torch.equal(sum(z.int() for z in m.values()),v.int()))
            self.assertTrue(torch.equal(m['RL_SL'],v))
    def test_contribution_and_decomposition_identity_including_empty(self):
        rng=np.random.default_rng(4);a=rng.random((3,19,23));y=rng.random(a.shape);base=rng.random(a.shape)
        q=np.zeros((19,23),bool);q[:4]=1;m={'A':q,'B':~q,'empty':np.zeros_like(q)}
        rows=quadrant_rows(a,y,base,base,a,m,{})
        self.assertAlmostEqual(sum(z['contribution'] for z in rows),float(((a-y)**2).mean()),14)
        self.assertLess(max(z['identity_error'] for z in rows),1e-14)
        self.assertIsNone(rows[-1]['mse']);self.assertEqual(rows[-1]['contribution'],0)
    def test_constant_corr_is_na(self):
        p=np.zeros((3,8,8));t=np.random.default_rng(2).normal(size=p.shape)
        rows=residual_rows(p,t,{'whole':np.ones((8,8),bool)},{} )
        self.assertTrue(all(z['pearson'] is None and z['spearman'] is None and z['corr_valid_n']==0 for z in rows))
    def test_mean_gate_uses_actual_post_tanh_spatial_mean(self):
        from torch import nn
        from rpsa_v4_model import QueryAdapter
        class Base(nn.Module):
            def __init__(self):
                super().__init__();self.qkv=nn.Conv2d(96,288,1,bias=False);self.qkv_dwconv=nn.Identity()
            def forward(self,x):return x*.2
        torch.manual_seed(7);m=QueryAdapter(Base(),{},.1);m.enable_query('CM1',19,False);m.eval()
        with torch.no_grad():m.query.last.weight.normal_(0,.4)
        x=torch.rand(1,96,16,16);r=torch.rand(1,1,16,16);m.current={'phi':(r,r),'edge':r}
        m(x);g=m.outputs['g'];raw=m.outputs['raw_g']
        self.assertGreater(float(raw.var((-2,-1)).sum()),0)
        self.assertTrue(torch.equal(g,raw.mean((-2,-1),keepdim=True).expand_as(g)))
class WholeWriteContracts(unittest.TestCase):
    def test_real_write_controls_keep_reads_and_auxiliary_head(self):
        from torch import nn
        from rpsa_v3_adapter import SpatialAdapter
        from rpsa_v4_model import QueryAdapter
        class Base(nn.Module):
            def __init__(self):
                super().__init__();self.qkv=nn.Conv2d(96,288,1,bias=False);self.qkv_dwconv=nn.Conv2d(288,288,3,padding=1,groups=288,bias=False)
            def forward(self,x):return x*.2
        torch.manual_seed(33)
        old=SpatialAdapter(Base(),{},.1)
        with torch.no_grad():old.delta.weight.normal_(0,.002)
        q=QueryAdapter(Base(),{},.1);q.load_state_dict(old.state_dict(),strict=True)
        cuda_before=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        cpu_before=torch.get_rng_state()
        q.enable_query('C11',12,False);q.eval()
        self.assertTrue(torch.equal(cpu_before,torch.get_rng_state()))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(cuda_before,torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])))
        x=torch.rand(1,96,16,24);ph=torch.rand(1,1,16,24);context={'phi':(ph,ph),'edge':ph}
        old.current=context;q.current=context
        with torch.no_grad():
            ref=old(x);initial=q(x)
            self.assertLess(float((ref-initial).abs().max()),1e-6)
            q.query.last.weight.normal_(0,.2);normal=q(x);aux=dict(q.outputs)
            q.reuse_reads=True
            for mode in ['ones','mean','shift_g','shift_prior_inputs','rms','no_bg','no_rain','no_x','all_off']:
                q.write_mode=mode;yy=q(x)
                for k in ['bg_indices','rain_indices','bg','rain','r_hat','s_hat','r2','u2']:
                    self.assertTrue(torch.equal(aux[k],q.outputs[k]),k+' '+mode)
                if mode=='all_off':self.assertTrue(torch.equal(yy,x*.2))
                if mode=='ones':self.assertLess(float((yy-ref).abs().max()),1e-6)
                if mode=='rms':
                    for j,d in enumerate(q.outputs['pieces']):
                        got=(q.outputs['g'][:,j:j+1]*d).square().mean()
                        want=(aux['g'][:,j:j+1]*d).square().mean()
                        self.assertTrue(torch.allclose(got,want,rtol=1e-5,atol=1e-10))
            q.write_mode='gt_off_bg_RH_SH';q.gt_masks={'RH_SH':torch.zeros(1,1,16,24,dtype=torch.bool)}
            q.gt_masks['RH_SH'][...,:8,:8]=True;q(x)
            self.assertTrue((q.outputs['g'][:,0:1][q.gt_masks['RH_SH']]==0).all())
            q.train()
            with self.assertRaises(ValueError):q(x)

if __name__=='__main__':unittest.main()
