"""Regression checks for the corrected local diagnostic protocol."""
import sys
from pathlib import Path
import unittest

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnose_local_degradation_v3 import align_reliability, padding_alignment_regression


class LocalDegradationV3(unittest.TestCase):
    def test_padded_alignment_for_all_required_shapes(self):
        records = padding_alignment_regression()
        self.assertEqual([(r['input_height'], r['input_width']) for r in records],
                         [(321, 481), (481, 321), (320, 480)])
        self.assertTrue(all(r['max_abs_vs_reference'] == 0 for r in records))

    def test_alignment_preserves_bounds_and_target_shape(self):
        for shape, target in [((321, 481), (164, 244)), ((481, 321), (244, 164)), ((320, 480), (160, 240))]:
            value = np.linspace(0, 1, shape[0] * shape[1], dtype=np.float32).reshape(shape)
            aligned, meta = align_reliability(value, shape)
            self.assertEqual(tuple(aligned.shape[-2:]), target)
            self.assertGreaterEqual(float(aligned.min()), 0)
            self.assertLessEqual(float(aligned.max()), 1)
            self.assertEqual(meta['padding']['padding_mode'], 'reflect')

    def test_alignment_differs_from_unpadded_resize_on_non_multiple(self):
        shape = (321, 481)
        value = np.zeros(shape, dtype=np.float32)
        value[-1, -1] = 1
        aligned, _ = align_reliability(value, shape)
        unpadded = F.interpolate(torch.from_numpy(value)[None, None], size=(164, 244), mode='area')
        self.assertGreater(float((aligned - unpadded).abs().max()), 0)


if __name__ == '__main__':
    unittest.main()
