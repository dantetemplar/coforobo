"""Native sensor/render tests. The WBC interpreter receives pre-generated scene manifests."""
import unittest
import numpy as np

from experiments.common.barista import condition
from experiments.common.feedback_video import observations
from experiments.ppo.train_full import VALIDATION, eval_cases


class Perception(unittest.TestCase):
    def test_paired_reset_changes_grinder_between_pairs(self):
        conditions = [condition(*case) for case in eval_cases(VALIDATION)]
        for (pose, push), (static, none) in zip(conditions[::2], conditions[1::2], strict=True):
            np.testing.assert_array_equal(pose, static)
            self.assertIsNone(none)
            self.assertGreater(np.linalg.norm(push[1:]), 0.)
        self.assertFalse(np.array_equal(conditions[0][0][3:], conditions[2][0][3:]))

    def test_display_uses_full_frames_and_never_looks_ahead(self):
        rgb = np.zeros((3, 2, 448, 544, 3), dtype=np.uint8)
        rgb[0, 0, :20, :20] = [255, 0, 0]
        rgb[0, 1, -20:, -20:] = [0, 0, 255]
        rgb[1:] = 220
        log = dict(image_ms=np.array([1200, 1300, 4800]), stream_locked=np.arange(49) >= 37, rgb=rgb)
        t, net, pair = observations(log, 1299)
        self.assertEqual((t, net), (1200, 'GRU'))
        np.testing.assert_array_equal(pair, rgb[0])
        self.assertEqual(observations(log, 4799)[0], 1300)
        t, net, pair = observations(log, 4800)
        self.assertEqual((t, net), (4800, 'DINOv2'))
        np.testing.assert_array_equal(pair, rgb[2])
        log['station_vision'] = np.zeros((49, 4))
        t, net, pair = observations(log, 1299)
        self.assertEqual((t, net), (1200, 'DINOv2 refresh'))
        np.testing.assert_array_equal(pair, rgb[0])
