import unittest
import numpy as np
import torch
from rpsa_v3_common import sobel,residual_target,map_metrics,tokens,select,ANCHORS

class Contracts(unittest.TestCase):
    def test_rgb_gradients_do_not_cancel(self):
        x=torch.zeros(1,3,9,9)
        x[:,0,:,4:]=1
        x[:,1,:,:4]=1
        self.assertGreater(float(sobel(x)[0,0,4,3]),.1)
    def test_uncertainty_is_normalized_and_clipped(self):
        x=torch.zeros(1,3,5,5);x[:,:,2,2]=1
        r,u=residual_target(x,torch.zeros_like(x),{'tau_r':1,'tau_u':.1})
        self.assertEqual(float(u.max()),1.)
        self.assertEqual(float(r[0,0,2,2]),1.)
    def test_calibration_bins_partition_ties_once(self):
        p=np.full((4,4),.5);t=np.zeros_like(p)
        metrics,bins=map_metrics(p,t,True)
        self.assertEqual(sum(b['count'] for b in bins),p.size)
        self.assertAlmostEqual(metrics['calibration_error10'],.5)
        self.assertEqual(metrics['hit20'],.2)
    def test_window_tokens_keep_head_channel_and_position(self):
        x=torch.arange(96*8*16).reshape(1,96,8,16).float()
        t=tokens(x)
        for w,h,k,c in [(0,0,1,0),(1,3,63,23),(0,2,8,7)]:
            self.assertEqual(t[w,h,k,c],x[0,h*24+c,k//8,w*8+k%8])
    def test_selection_has_exactly_24_distinct_keys_and_anchors(self):
        s=torch.randn(2,4,64,64)
        z=select(s)
        self.assertEqual(z.shape,(2,4,64,24))
        self.assertTrue((z[...,:4]==torch.tensor(ANCHORS)).all())
        self.assertTrue((z.sort(-1).values.diff(dim=-1)>0).all())
if __name__=='__main__':unittest.main()
