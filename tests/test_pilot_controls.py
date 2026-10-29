"""Ensure intervention controls retain the declared budget and targeted head."""
import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from intervene_channels import deletion_masks
from train import sample_batch
from common import ROOT
import json
import random


class PilotControls(unittest.TestCase):
    def test_masks_have_fixed_budget_and_untouched_other_heads(self):
        scores={'h':torch.arange(24).float().reshape(1,1,24).expand(1,8,24),
                'u':torch.arange(24).float().flip(0).reshape(1,1,24).expand(1,8,24),
                'a':torch.roll(torch.arange(24).float(),7).reshape(1,1,24).expand(1,8,24)}
        masks=deletion_masks(scores,0,6,9)
        self.assertEqual(len(masks),16)
        for name,mask,ids in masks:
            self.assertEqual(int((~mask).sum()),6,name)
            self.assertEqual(len(set(ids)),6,name)
            self.assertTrue(mask[:,1:].all(),name)
            self.assertEqual(set(ids),set((~mask[0,0]).nonzero().flatten().tolist()))
        self.assertEqual(masks[0][2],list(range(18,24)))
        self.assertEqual(masks[1][2],list(range(6)))
        strata=torch.tensor_split(torch.argsort(scores['a'][0,0],stable=True),3)
        target=[sum(int(i) in masks[0][2] for i in s) for s in strata]
        for name,_,ids in masks:
            if name.startswith('amplitude_matched'):
                self.assertEqual([sum(int(i) in ids for i in s) for s in strata],target)
        repeat=deletion_masks(scores,0,6,9)
        self.assertEqual([x[2] for x in masks],[x[2] for x in repeat])

    def test_augmentation_keeps_paired_pixels_aligned(self):
        rows=list(map(json.loads,(ROOT/'manifests/rain200l_v1/pairs.jsonl').read_text().splitlines()))
        row=next(r for r in rows if r['project_split']=='train').copy()
        row['gt_path']=row['input_path']
        a,b=sample_batch([row],ROOT/'datasets/Rain200L',8,32,random.Random(7))
        self.assertEqual(a.shape,(8,3,32,32))
        self.assertTrue(torch.equal(a,b))
        c,d=sample_batch([row],ROOT/'datasets/Rain200L',8,32,random.Random(7))
        self.assertTrue(torch.equal(a,c) and torch.equal(b,d))


if __name__=='__main__':
    unittest.main()
