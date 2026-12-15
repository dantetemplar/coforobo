"""Official H2 RL drive table: values and provenance in h2/src/coforobo_h2/drives.py."""

from __future__ import annotations

import unittest

import numpy as np
from coforobo_h2 import drives

from coforobo.env.bare import BareStation


class OfficialDrives(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = BareStation.draw(17875000)

    def test_rl_lab_table(self) -> None:
        base, _ = self.cfg.build()
        m, _ = self.cfg.build()
        changes = drives.apply(m)
        for name, kp, kd, effort in (
                ('left_shoulder_pitch_joint', 40., 2., 54.), ('left_elbow_joint', 40., 2., 54.),
                ('left_wrist_pitch_joint', 20., 1., 25.), ('left_wrist_yaw_joint', 20., 1., 25.),
                ('waist_pitch_joint', 150., 3., 120.), ('left_hip_pitch_joint', 200., 4., 360.),
                ('left_ankle_pitch_joint', 40., 2., 66.), ('right_ankle_roll_joint', 40., 2., 19.),
                ('head_pitch_joint', 30., 1., 50.)):
            a = m.actuator(name).id
            j = m.actuator_trnid[a, 0]
            self.assertEqual(changes[name]['source'], 'unitree_rl_lab isaaclab3.0 UNITREE_H2_CFG')
            self.assertAlmostEqual(float(m.actuator_gainprm[a, 0]), kp, places=6)
            self.assertAlmostEqual(float(-m.actuator_biasprm[a, 2]), kd, places=6)
            self.assertAlmostEqual(float(m.actuator_forcerange[a, 1]), effort, places=6)
            self.assertAlmostEqual(float(m.dof_armature[m.jnt_dofadr[j]]), .01, places=6)
        self.assertEqual(changes['left_shoulder_pitch_joint']['velocity'], 21.9)
        self.assertEqual(changes['left_wrist_pitch_joint']['velocity'], 37.7)
        # Dex3 hand actuators are outside the H2 body table and remain untouched.
        self.assertNotIn('left_hand_thumb_0_joint', changes)
        self.assertAlmostEqual(float(m.actuator_gainprm[m.actuator('left_hand_thumb_0_joint').id, 0]),
                               float(base.actuator_gainprm[base.actuator('left_hand_thumb_0_joint').id, 0]))

    def test_every_body_joint_is_covered(self) -> None:
        m, _ = self.cfg.build()
        changed = drives.apply(m)
        for a in range(m.nu):
            name = m.joint(m.actuator_trnid[a, 0]).name
            if '_hand_' in name:
                self.assertNotIn(name, changed)
            else:
                self.assertIn(name, changed)

    def test_sync_servo(self) -> None:
        m, _ = self.cfg.build()
        drives.apply(m)
        class Servo:
            kp = np.zeros(m.nu)
            kv = np.zeros(m.nu)
        s = drives.sync_servo(m, Servo())
        np.testing.assert_array_equal(s.kp, m.actuator_gainprm[:, 0])
        np.testing.assert_array_equal(s.kv, -m.actuator_biasprm[:, 2])
