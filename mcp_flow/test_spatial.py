"""Pure planning, achieved six-axis targets, safety bounds, and no movement on rejection."""
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from .spatial_teacher import TCP, Spatial, curve, tcp, warp


class Waypoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.t = Spatial(831091)
        cls.right = cls.t.plan_reach(*cls.t.grip[:5])

    def test_six_axis(self):
        t = self.t
        state = t.cell.data.qpos.copy()
        for side, base, arm in [('left', t.pending, slice(24, 31)), ('right', self.right, slice(38, 45))]:
            plan = curve([[.5, -8, 3, 12, 2, -1, 3]])
            output = warp(t.model, base, side, plan)
            keep = np.ones(67, bool)
            keep[arm] = False
            np.testing.assert_array_equal(output[:, keep], base[:, keep])
            np.testing.assert_allclose(output[[0, -1]], base[[0, -1]], atol=1e-10)
            d = mj.MjData(t.model)
            i = len(base)//2
            d.qpos[:] = base[i]
            mj.mj_kinematics(t.model, d)
            p, r = tcp(d, side, TCP[side])
            d.qpos[:] = output[i]
            mj.mj_kinematics(t.model, d)
            x, rot = tcp(d, side, TCP[side])
            result = np.r_[1000*(x-p), Rotation.from_matrix(rot @ r.T).as_rotvec(degrees=True)]
            np.testing.assert_allclose(result, plan(i/(len(base)-1)), atol=.003)
        np.testing.assert_array_equal(t.cell.data.qpos, state)
        self.assertEqual(t.tick, 0)

    def test_refusal(self):
        for path in [[], [[0, 0, 0, 0, 0, 0, 1]], [[.5, 0, 0, 0, 0, 0, 0]],
                     [[.5, 0, 0, np.nan, 0, 0, 1]], [[.5, 35, 0, 0, 0, 0, 1]],
                     [[.4, 1, 0, 0, 0, 0, 1], [.39, 0, 0, 0, 0, 0, 1]]]:
            with self.assertRaises(ValueError):
                self.t.steer(path)
        with self.assertRaises(ValueError):
            curve([[.5, 0, 0, -3, 0, 0, 1]], True)
        self.assertEqual(self.t.tick, 0)
        self.assertEqual(self.t.stage, 'left')

    def test_hover_target_is_preserved_and_measurable(self):
        t = self.t
        plan = curve([[.5, 0, 0, 12, 0, 0, 1], [1., 3., -2., 1., 0, 0, 1.]])
        goals = warp(t.model, t.pending, 'left', plan)
        d = mj.MjData(t.model)
        d.qpos[:] = goals[-1]
        mj.mj_kinematics(t.model, d)
        with patch.object(t, 'stage', 'pickup'):
            np.testing.assert_allclose(t.hover_error(d), [-3., 2., -1., 0., 0., -1.], atol=.003)
        with self.assertRaises(ValueError):
            curve([[1., 3., -2., 1., 0, 0, 1.]], True)
        with self.assertRaises(ValueError):
            curve([[1., 7., -2., 1., 0, 0, 1.]])

    @unittest.skip('old experiments.spatial data module was removed in repo v3')
    def test_paired_reset_not_in_training(self):
        from experiments.spatial.spatial_probe import groups
        data = dict(base={1: 'a', 2: 'b'}, live={1: 'c', 2: 'd'})
        result = groups(data, 1)
        self.assertEqual(result['base'], ['b'])
        self.assertEqual(result['live'], ['d'])
        self.assertEqual(result['mixed'], ['b', 'd'])

    def test_correction_is_motor_only(self):
        t = self.t
        with patch.object(t, 'stage', 'pickup'), patch.object(t, 'last', t.pending[-1]), \
                patch.object(t, 'execute') as execute, patch.object(t, 'trims', 0):
            t.trim([2., 0., 1., .4, 0., 0.], 300)
            _, q = execute.call_args.args
            np.testing.assert_allclose(q[0], t.last, atol=1e-9)
            self.assertGreater(abs(q[-1]-q[0]).max(), .001)
            np.testing.assert_allclose(q[:, 31:]-q[0, 31:], 0.)
            with self.assertRaises(ValueError):
                t.trim([np.inf]*6, 300)
            t.trims = 2
            with self.assertRaises(ValueError):
                t.trim([.1]*6, 300)
