"""Protect scene-level aggregation and signed diagnostic effects."""
import sys
from pathlib import Path
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from diagnose_controlled import add_effect, error_metrics
from summarize_controlled import describe, strategy_value


class ControlledStatistics(unittest.TestCase):
    def test_mask_repeats_average_before_scene_distribution(self):
        first=[{'strategy':f'random_{i}','delta_mse':float(i)} for i in range(5)]
        second=[{'strategy':f'random_{i}','delta_mse':10.} for i in range(5)]
        record=describe([strategy_value(rows,'random','delta_mse') for rows in (first,second)])
        self.assertEqual(record['n'],2)
        self.assertEqual(record['mean'],6.)
        self.assertEqual(record['ci95'],[2.,10.])

    def test_signed_and_region_error_keeps_improvements(self):
        gt=np.zeros((2,2,3),dtype=np.float32)
        baseline=np.full_like(gt,.5); modified=baseline.copy(); modified[0]=.25
        regions={'top':np.array([[True,True],[False,False]]),'empty':np.zeros((2,2),dtype=bool)}
        effect=add_effect(error_metrics(modified,gt,regions),error_metrics(baseline,gt,regions))
        self.assertAlmostEqual(effect['delta_mse'],-.09375)
        self.assertAlmostEqual(effect['delta_top_mse'],-.1875)
        self.assertGreater(effect['delta_psnr'],0)
        self.assertIsNone(effect['delta_empty_mse'])


if __name__=='__main__': unittest.main()
