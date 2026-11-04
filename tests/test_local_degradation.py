"""Pure counterfactual construction checks; no model forward."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diagnose_local_degradation import (construct_inputs, gaussian_mask,
                                        local_residual_float, reliability_maps)


class LocalDegradation(unittest.TestCase):
    def setUp(self):
        yy, xx = np.mgrid[:32, :40]
        self.gt = np.stack([yy / 31, xx / 39, (yy + xx) / 70], axis=-1).astype(np.float32)
        self.rain = np.clip(self.gt + .15 * np.sin(xx[..., None] / 2), 0, 1).astype(np.float32)
        self.mask, _ = gaussian_mask(32, 40, 17)

    def test_constructed_inputs_keep_float_contract(self):
        patterns, matching = construct_inputs(self.rain, self.gt, self.mask)
        self.assertEqual(set(patterns), {'clean', 'original_rain', 'localized', 'global_l1', 'global_l2'})
        for image in patterns.values():
            self.assertEqual(image.dtype, np.float32)
            self.assertGreaterEqual(float(image.min()), 0)
            self.assertLessEqual(float(image.max()), 1)
        self.assertAlmostEqual(float(np.abs(patterns['localized'] - self.gt).mean()),
                               float(np.abs(patterns['global_l1'] - self.gt).mean()), places=6)
        self.assertAlmostEqual(float(np.square(patterns['localized'] - self.gt).mean()),
                               float(np.square(patterns['global_l2'] - self.gt).mean()), places=6)
        self.assertGreater(matching['c_l1'], 0)
        self.assertGreater(matching['c_l2'], 0)

    def test_proxy_is_recomputed_and_maps_have_fixed_bounds(self):
        patterns, _ = construct_inputs(self.rain, self.gt, self.mask)
        original = local_residual_float(patterns['original_rain'], self.gt)
        localized = local_residual_float(patterns['localized'], self.gt)
        self.assertGreater(float(np.abs(original - localized).mean()), 0)
        maps = reliability_maps(localized, .1, 4)
        self.assertEqual(len(maps), 16)
        for value in maps.values():
            self.assertTrue(np.isfinite(value).all())
            self.assertGreaterEqual(float(value.min()), 0)
            self.assertLessEqual(float(value.max()), 1)

    def test_shift_contract(self):
        maps = reliability_maps(self.rain[..., 0], .1, 4)
        self.assertTrue(any(name.endswith('shift_y') for name in maps))
        self.assertTrue(any(name.endswith('shift_x') for name in maps))


if __name__ == '__main__':
    unittest.main()
