"""Regression checks: a landed holder cannot substitute for a left hand grip."""

from __future__ import annotations

import unittest

import mujoco as mj
import numpy as np

from coforobo.env.press_cell import PressCell, Station
from coforobo.scene.pickup_motion import home_pose, wrist_pose
from coforobo.teacher.held_press import PLACE, HeldCell, HeldTamp


class HoldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.domain = Station.draw(831091)
        cls.m, cls.bed = cls.domain.build()

    def test_release_is_not_allowed(self) -> None:
        c = HeldCell(self.domain, self.m, self.bed, home_pose(self.m))
        c.free_left = c.returned = c.picked = True
        self.assertFalse(PressCell.lost_grasp(c, False, True, 0.))
        self.assertTrue(c.lost_grasp(False, True, 0.))
        self.assertTrue(c.lost_grasp(True, False, 0.))
        self.assertFalse(c.lost_grasp(True, True, 0.))

    def test_turn_and_lean_keep_holder_and_fingers(self) -> None:
        x, y, yaw, *_ = PLACE
        m, d = self.m, mj.MjData(self.m)
        q = wrist_pose(m, home_pose(m), [x, y, 1.065], yaw)
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        hand = d.body('left_hand_mount')
        goal, rotation = hand.xpos.copy(), hand.xmat.copy()
        poses = np.tile(q, (31, 1))
        poses[:, 21] = np.linspace(0., .115, len(poses))
        planned = poses.copy()
        teacher = HeldTamp.__new__(HeldTamp)
        teacher.model = m
        teacher.coordinate_left(poses)
        # Only the seven left-arm joint targets can change. No tool pose or digit edits.
        np.testing.assert_array_equal(poses[:, :24], planned[:, :24])
        np.testing.assert_array_equal(poses[:, 31:], planned[:, 31:])
        for pose in poses:
            d.qpos[:] = pose
            mj.mj_kinematics(m, d)
            self.assertLess(np.linalg.norm(hand.xpos-goal), .00005)
            self.assertLess(np.linalg.norm(hand.xmat-rotation), .0005)

    def test_controlled_waypoint_fits_mat(self) -> None:
        x, y, yaw, *_ = PLACE
        theta = np.deg2rad(yaw)
        heel = [x, y]-.175*np.array([np.cos(theta), np.sin(theta)])
        mat = self.m.geom('mat')
        self.assertTrue((abs(heel-mat.pos[:2])+.012 < mat.size[:2]).all())
        self.assertTrue((abs(np.array([x, y])-mat.pos[:2])+.043 < mat.size[:2]).all())
        self.assertEqual(self.m.neq, 0)
