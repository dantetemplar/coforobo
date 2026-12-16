"""Checks for synthetic stereo visibility, independent of Modal and GL."""
import unittest

import numpy as np
import torch

from experiments.student.synthetic_depth import millimeters, visible_batch, visible_depth


class VisibilityTests(unittest.TestCase):
    geometry = dict(focal_px=100., baseline_m=.06, margin=8)

    def test_occluded_surface_and_margin(self):
        # 3 px at 2 m and 6 px at 1 m: columns 1 and 4 project to the same ray.
        z = np.full((2, 9), 2000, dtype=np.uint16)
        z[:, 4] = 1000
        expected = z.copy()
        expected[:, 1] = 0
        np.testing.assert_array_equal(visible_depth(z, self.geometry, 0), expected)
        np.testing.assert_array_equal(visible_batch(z[None], self.geometry, 0, device='cpu')[0], expected)

    def test_batch_and_reference_agree(self):
        rng = np.random.default_rng(42)
        z = rng.choice(np.array([0, 20, 500, 1000, 2000, 3000], np.uint16), (4, 17, 25))
        for radius in (0, 1, 2, 3):
            expected = np.stack([visible_depth(x, self.geometry, radius) for x in z])
            actual = visible_batch(z, self.geometry, radius, device='cpu')
            np.testing.assert_array_equal(actual, expected)
            tensor = visible_batch(torch.from_numpy(z), self.geometry, radius, device='cpu')
            self.assertIsInstance(tensor, torch.Tensor)
            np.testing.assert_array_equal(tensor.numpy(), expected)
            self.assertTrue(((actual == z) | (actual == 0)).all())

    def test_invalid_depth_is_zero(self):
        values = np.array([np.nan, np.inf, -1, 0, .4, 100.])
        np.testing.assert_array_equal(millimeters(values), [0, 0, 0, 0, 400, 65535])
