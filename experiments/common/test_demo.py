"""Demo resets, timing and contact geometry; no policy rollouts."""
import argparse
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from coforobo.world.pickup import SCENE
from coforobo.world.pickup_bc import CENTER, RANGE, place
from experiments.common.barista import condition
from experiments.common.demo import add_options, reset_scene
from experiments.common.feedback_video import FPS, frame_times
from experiments.tamping.scoop import clearance


class Demo(unittest.TestCase):
    def test_demo_cannot_enable_a_stress_case(self):
        parser = argparse.ArgumentParser()
        add_options(parser.add_mutually_exclusive_group())
        for args in (['--demo'], ['--demo', 'clean'], ['--demo', 'xy']):
            flags = parser.parse_args(args)
            self.assertIsNone(flags.stress_demo)
        self.assertEqual(parser.parse_args(['--demo']).demo, 'clean')
        self.assertIsNone(parser.parse_args(['--stress-demo', 'xy']).demo)

    def test_reset_omits_disturbance_and_covers_workspace(self):
        with patch('coforobo.night.night_trial.condition', side_effect=AssertionError('unexpected push sampler')):
            poses = []
            for i in range(128):
                pose, force = condition(i, 0, 'reset')
                self.assertIsNone(force)
                np.testing.assert_array_equal(pose, reset_scene(i))
                other, force = condition(i, 0, 'reset_xy')
                self.assertIsNone(force)
                np.testing.assert_array_equal(other[:3], pose[:3])
                np.testing.assert_array_equal(pose[3:], np.zeros(2))
                self.assertLessEqual(np.abs(other[3:]).max(), .006)
                poses.append(pose[:3])
            self.assertTrue((abs(poses-CENTER) <= RANGE).all())
            self.assertTrue((np.ptp(poses, axis=0) > 1.65*RANGE).all())

    def test_pose_is_applied_before_first_step(self):
        m = mj.MjModel.from_xml_path(str(SCENE))
        for seed in range(8):
            pose = reset_scene(seed)
            place(m, pose[:3])
            d = mj.MjData(m)
            mj.mj_forward(m, d)
            self.assertEqual(d.time, 0.)
            self.assertFalse(d.xfrc_applied.any())
            np.testing.assert_array_equal(d.body('basket').xpos[:2], pose[:2])
            delta = d.geom('heel').xpos[:2]-d.geom('mat').xpos[:2]
            self.assertTrue((abs(delta)+m.geom('heel').size[0] <= m.geom('mat').size[:2]).all())
            axis = d.body('basket').xpos-d.geom('heel').xpos
            self.assertAlmostEqual(np.degrees(np.arctan2(axis[1], axis[0])), pose[2])
        dimensions = clearance(m)
        self.assertAlmostEqual(dimensions['gap_mm'], 19.)
        self.assertGreater(dimensions['palm_thickness_mm'], dimensions['gap_mm'])

    def test_video_is_one_to_one_even_around_contact(self):
        for duration in (28000, 28200):
            frames = list(frame_times(duration))
            self.assertEqual(frames[0], 0)
            self.assertEqual(len(frames)*1000, duration*FPS)
            np.testing.assert_array_equal(np.diff(frames), np.full(len(frames)-1, 40))
