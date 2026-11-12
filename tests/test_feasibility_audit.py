"""Gate audit checks using small tensors; no training or dataset access."""
import sys
from pathlib import Path
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_feasibility import gate_intervention, paired_summary, compare_rows
from common import build_model
from feasibility_train import install_gate


class FeasibilityAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = build_model(seed=20261110)
        cls.gate = install_gate(cls.model, False).eval()

    def setUp(self):
        torch.manual_seed(0)
        with torch.no_grad():
            self.gate.gate_head[-1].weight.zero_()
            self.gate.gate_head[-1].bias.zero_()
            self.gate.gate_scale.fill_(.1)
        self.x = torch.randn(1, 96, 8, 10)

    def test_identity_for_nonzero_features(self):
        with torch.no_grad():
            expected = self.gate.base(self.x)
            actual = self.gate(self.x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)

    def test_constant_gate_cancels_and_off_restores(self):
        with torch.no_grad():
            self.gate.gate_head[-1].weight.normal_(std=.2)
            self.gate.gate_head[-1].bias.fill_(-.2)
            native = self.gate(self.x)
            with gate_intervention(self.gate, 'off'):
                off = self.gate(self.x)
            with gate_intervention(self.gate, 'constant'):
                constant = self.gate(self.x)
            restored = self.gate(self.x)
        torch.testing.assert_close(constant, off, rtol=1e-5, atol=2e-6)
        torch.testing.assert_close(native, restored, rtol=0, atol=0)

    def test_shift_preserves_gate_histogram(self):
        with torch.no_grad():
            self.gate.gate_head[-1].weight.normal_(std=.2)
            self.gate(self.x)
            before = self.gate.last_gate.flatten().sort().values
            with gate_intervention(self.gate, 'shift'):
                self.gate(self.x)
                after = self.gate.last_gate.flatten().sort().values
        torch.testing.assert_close(before, after, rtol=0, atol=0)

    def test_comparison_pairs_by_scene_not_row_order(self):
        rows = [{'scene_id':s, 'name':n, 'mode':'native', 'psnr':v}
                for s,n,v in [('a','left',1.),('b','left',4.),('b','right',3.),('a','right',0.)]]
        result = compare_rows(rows, 'left', 'native', 'right', 'native')
        self.assertEqual(result['mean'], 1.)
        self.assertEqual(result['ci95'], [1., 1.])
        with self.assertRaises(ValueError):
            paired_summary([1., np.nan])


if __name__ == '__main__':
    unittest.main()
