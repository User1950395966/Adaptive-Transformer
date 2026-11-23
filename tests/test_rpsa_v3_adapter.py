import unittest
import numpy as np
import torch
from rpsa_v3_adapter import windows,unwindow,aggregate,shuffle8,SpatialAdapter
from rpsa_v3_common import select

class AdapterContracts(unittest.TestCase):
    def test_window_inverse_preserves_all_channels_and_spatial_positions(self):
        for shape in [(2,96,16,24),(2,96,17,19)]:
            x=torch.arange(np.prod(shape)).reshape(shape).float()
            self.assertTrue(torch.equal(unwindow(windows(x),*shape[-2:]),x))
    def test_sparse_aggregation_matches_independent_selected_value_sum(self):
        torch.manual_seed(5)
        score=torch.randn(2,3,4,64,64)
        val=torch.randn(2,3,4,64,24)
        inds=select(score)
        out=aggregate(score,val,inds)
        # Independent one-query implementation, checking multiple query/window positions.
        for b,n,h,q in [(0,0,0,0),(1,2,3,63),(1,1,2,7)]:
            ix=inds[b,n,h,q]
            ref=(score[b,n,h,q,ix].softmax(-1)[:,None]*val[b,n,h,ix]).sum(0)
            self.assertTrue(torch.allclose(out[b,n,h,q],ref,atol=1e-6))
    def test_shuffle_preserves_values_and_gradient(self):
        x=torch.arange(2*16*24).reshape(2,1,16,24).float().requires_grad_()
        z=shuffle8(x)
        self.assertTrue(torch.equal(x.flatten().sort().values,z.flatten().sort().values))
        z.sum().backward()
        self.assertTrue((x.grad==1).all())
    def test_sparse_scores_receive_gradient(self):
        scores=torch.randn(1,1,4,64,64,requires_grad=True)
        values=torch.randn(1,1,4,64,24)
        aggregate(scores,values,select(scores)).square().mean().backward()
        self.assertGreater(float(scores.grad.abs().sum()),0)
if __name__=='__main__':unittest.main()
