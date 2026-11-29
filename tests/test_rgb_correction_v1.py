"""Numerical contracts for the new RGB head; tests perform no optimizer updates."""
import inspect,json,unittest
import numpy as np
import torch
from rgb_correction_v1_core import CorrectionHead,optimizer,object_hash,digest,ROOT,REGIONS,QUADS,up

class RGBCorrectionContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)
    def test_initialization_isolated_cpu_and_cuda_rng(self):
        cpu=torch.get_rng_state().clone();cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        a=CorrectionHead(401);b=CorrectionHead(402)
        self.assertTrue(torch.equal(cpu,torch.get_rng_state()))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(cuda,torch.cuda.get_rng_state_all())))
        self.assertNotEqual(object_hash(a.state_dict()),object_hash(b.state_dict()))
        self.assertEqual(sum(p.numel() for p in a.parameters()),22915)
    def test_zero_output_batch8_and_odd(self):
        h=CorrectionHead(401)
        with torch.no_grad():
            for n,y,x in [(8,134,134),(1,135,137)]:
                z=torch.randn(n,110,y,x);b=torch.rand(n,3,y,x)
                self.assertTrue(torch.equal(b+h(z),b))
        self.assertEqual(list(inspect.signature(h.forward).parameters),['z'])
    def test_nonzero_halo_matches_full(self):
        h=CorrectionHead(401)
        with torch.no_grad():
            h.rgb.weight.fill_(.003);h.rgb.bias.fill_(.01)
            z=torch.randn(1,110,151,167);z[:,108:]=0
            full=h(z)[...,9:137,13:141];patch=h(z[...,6:140,10:144])[...,3:-3,3:-3]
        self.assertLessEqual(float((full-patch).abs().max()),1e-6)
    def test_signed_target_and_gradient_equivalence(self):
        b=torch.rand(2,3,13,17);y=torch.rand_like(b);c=torch.randn_like(b,requires_grad=True)
        a=((b+c-y)**2).mean();d=((c-(y-b))**2).mean()
        ga=torch.autograd.grad(a,c,retain_graph=True)[0];gd=torch.autograd.grad(d,c)[0]
        self.assertLessEqual(float(abs(a-d)),1e-6);self.assertLessEqual(float((ga-gd).abs().max()),1e-7)
    def test_disabled_slots_and_hidden_gradients(self):
        h=CorrectionHead(401);z=torch.randn(2,110,17,19);z[:,108:]=0
        with torch.no_grad():h.rgb.weight.fill_(.001)
        (h(z)-torch.randn(2,3,17,19)).square().mean().backward()
        self.assertFalse(bool(h.first.weight.grad[:,108:].any()))
        for m in h.children():self.assertGreater(sum(float(p.grad.abs().sum()) for p in m.parameters()),0)
    def test_pad_upsample_then_original_crop(self):
        x=torch.arange(6,dtype=torch.float32).reshape(1,1,2,3)
        right=up(x,(8,8),(5,7));wrong=torch.nn.functional.interpolate(x,size=(5,7),mode='bilinear',align_corners=False)
        self.assertEqual(right.shape,(1,1,5,7));self.assertGreater(float(abs(right-wrong).max()),0)
    def test_state_restoration_without_updates(self):
        a=CorrectionHead(401);oa=optimizer(a)
        # Populate representative AdamW state without taking any optimization step.
        for p in a.parameters():oa.state[p]={'step':torch.tensor(17.),'exp_avg':torch.zeros_like(p),'exp_avg_sq':torch.ones_like(p)}
        b=CorrectionHead(402);b.load_state_dict(a.state_dict());ob=optimizer(b);ob.load_state_dict(oa.state_dict())
        self.assertEqual(object_hash(oa.state_dict()),object_hash(ob.state_dict()))
        with torch.no_grad():
            z=torch.randn(1,110,17,19);self.assertTrue(torch.equal(a(z),b(z)))
    def test_frozen_full_mask_source_hash_and_coverage(self):
        folder=ROOT/'runs/rpsa_v4_query_20261124/A0/region_cache';source=json.loads((folder/'index.json').read_text())['images'][0]
        ids=np.load(folder/(source['sample_id'].replace('/','_')+'.npz'))['full_quadrant_ids']
        self.assertEqual(digest(ids),source['full_mask_sha256']);self.assertEqual(ids.dtype,np.uint8)
        self.assertTrue((ids<4).all());self.assertTrue(np.all(sum((ids==q).astype(int) for q in range(4))==1))

if __name__=='__main__':unittest.main()
