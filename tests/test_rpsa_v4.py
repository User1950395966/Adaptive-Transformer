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
    def test_mean_gate_is_mean_after_tanh(self):
        z=torch.tensor([0.,1.,4.]);g=1+.5*z.tanh()
        self.assertGreater(abs(float(g.mean()-(1+.5*z.mean().tanh()))),.01)
if __name__=='__main__':unittest.main()
