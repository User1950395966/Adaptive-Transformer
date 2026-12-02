import unittest

from rgb_correction_v1_e4_audit import window
from rgb_correction_v1_e4_run import guard


def observation(step, mse, passed=True):
    return {'step': step, 'guard_pass': passed, 'metrics': {
        'mse': {'mu': mse}, 'ssim': {'mu': .986}, 'psnr': {'mu': 38.5}}}


class E4StoppingTests(unittest.TestCase):
    def test_parent_is_first_interval_anchor(self):
        obs = [observation(t, .00017) for t in range(2000, 4501, 500)]
        step, intervals = window(obs)
        self.assertEqual(step, 3500)
        self.assertEqual(intervals[0]['from_step'], 2000)

    def test_equality_is_not_stable(self):
        threshold = 1.0005 / 1.0 - 1
        obs = [observation(2000, 1.0), observation(2500, 1.0005)]
        _, intervals = window(obs, threshold)
        self.assertFalse(intervals[0]['stable'])

    def test_failed_guard_cannot_count_toward_window(self):
        obs = [observation(t, .00017, passed=t != 2500) for t in range(2000, 4001, 500)]
        self.assertEqual(window(obs)[0], 4000)

    def test_guard_does_not_require_interval_pass(self):
        self.assertTrue(guard({'lpips': {'point': -.005, 'q95': .01}, 'psnr': {'point': -.05},
                               'ssim': {'point': -.0005}, 'mse': {'point': .01}}))
