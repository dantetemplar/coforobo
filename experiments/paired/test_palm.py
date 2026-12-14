"""The transfer diagnostic must not turn a catch into a continuous grasp."""
import unittest

import numpy as np

from experiments.paired.palm import longest, score


def example():
    n = 3000
    height = np.zeros(n)
    height[500:] = .12
    loads = np.ones((n, 4))
    loads[:1500, 3] = 0.
    return dict(basket_xyz=np.column_stack([np.zeros((n, 2)), height]), mat_N=(height == 0).astype(float),
                load_N=loads, palm_sleeve_N=loads[:, 3].copy(), palm_up=np.ones(n),
                palm_xyz_N=np.ones((n, 3)), tactile=np.ones((n, 33)), tilt_deg=np.zeros(n))


class Palm(unittest.TestCase):
    def test_loss_of_contact_counts_each_millisecond(self):
        log = example()
        self.assertTrue(score(log, 1000, set())['continuous_transfer'])
        log['load_N'][1101:1112] = 0.
        log['load_N'][1300:1303] = 0.
        report = score(log, 1000, set())
        self.assertFalse(report['continuous_transfer'])
        self.assertTrue(report['palm_supported'])
        self.assertEqual(report['no_contact_ms'], 14)
        self.assertEqual(report['max_gap_ms'], 11)
        self.assertEqual(longest(np.zeros(30, bool)), 0)
        self.assertEqual(longest(np.ones(30, bool)), 30)

    def test_rim_or_fingers_are_not_palm_support(self):
        log = example()
        log['palm_sleeve_N'][:] = 0.
        self.assertFalse(score(log, 1000, set())['palm_supported'])
        log = example()
        log['palm_xyz_N'][:, 2] = -1.
        self.assertFalse(score(log, 1000, set())['palm_supported'])
        log = example()
        log['palm_up'][:] = -.9
        self.assertFalse(score(log, 1000, set())['palm_supported'])
        self.assertFalse(score(example(), 1000, {('mat', 'palm')})['palm_supported'])

    def test_missing_digit_is_reported_separately(self):
        log = example()
        log['load_N'][-200:, 0] = 0.
        report = score(log, 1000, set())
        self.assertTrue(report['palm_supported'])
        self.assertFalse(report['three_fingers_end'])
