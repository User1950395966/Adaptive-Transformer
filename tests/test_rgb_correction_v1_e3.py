"""E3 route/state/decision boundaries, synthetic tensors, zero optimization steps."""
import json,unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np,torch
from rgb_correction_v1_e3_core import E3Cache,condition_slots,pixel_guard,object_hash,rng_state,CorrectionHead,optimizer,load_cal
from rgb_correction_v1_e3_decide import practical,choose_candidate

class E3DecisionContracts(unittest.TestCase):
    def test_exact_practical_boundary(self):
        p=practical(.00927675,.0093,-.0006)
        self.assertTrue(p['practical_pass']);self.assertTrue(p['interval_improvement_pass']);self.assertFalse(p['strong_margin_supported'])
        self.assertFalse(practical(.0092767500001,.0093,-.0001)['practical_pass'])
    def test_interval_strict_zero_and_strong_margin(self):
        self.assertFalse(practical(.00927,.0093,0.)['interval_improvement_pass'])
        self.assertFalse(practical(.00927,.0093,-.0025)['strong_margin_supported'])
        self.assertTrue(practical(.00926,.0093,-.003)['strong_margin_supported'])
    def test_reliable_but_too_small_and_uncertain_gain(self):
        self.assertFalse(practical(.00928,.0093,-.0001)['practical_pass'])
        p=practical(.00927,.0093,.0001);self.assertTrue(p['practical_pass']);self.assertFalse(p['interval_improvement_pass'])
    def test_pixel_guard_strict_and_inclusive(self):
        v={m:{'point':p,'q05':lo,'q95':hi} for m,p,lo,hi in [('psnr',-.05,-.049,0),('ssim',-.0005,-.00049,0),('mse',.01,0,.009)]}
        self.assertTrue(pixel_guard(v)['pass']);v['mse']['q95']=.01;self.assertFalse(pixel_guard(v)['pass'])
        v['mse']['q95']=.009;v['psnr']['q05']=-.05;self.assertFalse(pixel_guard(v)['pass'])
    def test_candidate_single_priority_and_tie(self):
        e={'R':True,'S':True,'RS':True};g={'R':[.003,.004,.005],'S':[.003+5e-13,.005,.006]}
        self.assertEqual(choose_candidate(e,g),'R');g['S']=[.004]*3;self.assertEqual(choose_candidate(e,g),'S')
        self.assertEqual(choose_candidate({'RS':True},{ }),'RS');self.assertIsNone(choose_candidate({},{}))
    def test_schema_and_optimizer_name_mapping_slices(self):
        head=CorrectionHead(401);op=optimizer(head)
        for p in head.parameters():op.state[p]={'step':torch.tensor(1500.),'exp_avg':torch.zeros_like(p),'exp_avg_sq':torch.zeros_like(p)}
        self.assertIn(head.first.weight,op.state);self.assertNotIn(head.first.weight[:,108],op.state)
        self.assertEqual(head.first.weight.grad,None)

@unittest.skipUnless(torch.cuda.is_available(),'CUDA route alignment contract')
class E3RouteContracts(unittest.TestCase):
    def setUp(self):
        self.cache=E3Cache.__new__(E3Cache);c=self.cache;cal=load_cal();c.cal=cal
        h,w=19,23;fh,fw=12,12;padded=(24,24)
        rng=np.random.default_rng(7);entry={k:rng.random(shape,dtype=np.float32) for k,shape in [('I',(3,h,w)),('B',(3,h,w)),('X',(96,fh,fw)),('cues',(3,fh,fw)),('r',(1,fh,fw)),('s',(1,fh,fw)),('proxy_r',(1,fh,fw)),('proxy_s',(1,fh,fw))]}
        c.base=SimpleNamespace(tensor=lambda e,k:torch.from_numpy(e[k])[None].cuda());c.meta={'x':{'H':h,'W':w,'padded_shape':padded}};c.get=lambda row:entry
        self.entry=entry;self.row={'sample_id':'x'}
    def test_all_routes_match_native_reference(self):
        for typ in ['zero','real','mean','shift','proxy']:
            route=tuple('zero' if typ=='zero' else typ+'_'+key for key in ['r','s'])
            z,b,h=self.cache.aligned(self.row,route);ref=condition_slots(self.entry,self.cache.meta['x'],self.cache.cal,route)
            self.assertTrue(torch.equal(z[:,108:],ref));self.assertTrue(torch.isfinite(z).all())
    def test_shared_equal_slots_different(self):
        r,b,hr=self.cache.aligned(self.row,('real_r','zero'));s,b2,hs=self.cache.aligned(self.row,('zero','real_s'))
        self.assertTrue(torch.equal(r[:,:108],s[:,:108]));self.assertTrue(torch.equal(b,b2));self.assertEqual(hr['shared'],hs['shared']);self.assertNotEqual(hr['z'],hs['z'])
    def test_mean_and_shift_full_valid_domain(self):
        z,b,h=self.cache.aligned(self.row,('mean_r','shift_s'));self.assertEqual(int(torch.unique(z[:,108]).numel()),1)
        real=self.cache.aligned(self.row,('real_r','real_s'))[0]
        self.assertTrue(torch.equal(z[:,109],torch.roll(real[:,109],(19//2,23//2),(-2,-1))))
    def test_fast_cache_forward_and_gradients_identical(self):
        from rgb_correction_v1_e3_fastcache import aligned_tensors
        a,base,metadata=self.cache.aligned(self.row,('real_r','real_s'))
        b,base2=aligned_tensors(self.cache,self.row,('real_r','real_s'))
        self.assertTrue(torch.equal(a,b));self.assertTrue(torch.equal(base,base2))
        head=CorrectionHead(401).cuda()
        with torch.no_grad():head.rgb.weight.fill_(.001)
        pa=head(a);pb=head(b);self.assertTrue(torch.equal(pa,pb))
        # Reflect-pad CUDA backward is nondeterministic; CPU verifies the identical graph inputs.
        cpu=CorrectionHead(401);cpu.load_state_dict(head.cpu().state_dict())
        ga=torch.autograd.grad(cpu(a.cpu()).square().mean(),list(cpu.parameters()))
        gb=torch.autograd.grad(cpu(b.cpu()).square().mean(),list(cpu.parameters()))
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(ga,gb)))
    def test_prediction_route_has_no_GT_access(self):
        # Any attempt to ask fake input-only cache for a GT member would fail.
        self.assertNotIn('Y',self.entry)
        before=object_hash(rng_state());self.cache.aligned(self.row,('real_r','real_s'));self.assertEqual(before,object_hash(rng_state()))

if __name__=='__main__':unittest.main()
