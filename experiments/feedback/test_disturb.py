"""No push metadata is exposed to the fast controller. Timings use physical samples."""
import unittest
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from experiments.common.appearance import VERSION, before, check_exposures, grounds, rig
from experiments.common.disturb import RobotPush, TorsoPush, balance, recorded_push
from experiments.common.policy import OUT
from experiments.feedback.reflex import AXES, LIMIT, SIZE, Reflex


class Camera(unittest.TestCase):
    def test_fill_uses_previous_completed_sample(self):
        dose = np.array([0., .4, .7, 1.])
        self.assertEqual(before(dose, 0), 0.)
        self.assertEqual(before(dose, 2), .4)
        for period in (1, 20):
            record = dict(appearance=VERSION, dt=period*.001, dose=dose, image_ms=np.array([0, 2])*period,
                          rgb=np.zeros(2), image_fill=np.array([0., .4]))
            check_exposures(record)
            record['image_fill'][1] = .7
            with self.assertRaises(AssertionError):
                check_exposures(record)

    def test_render_only_and_reset(self):
        model = mj.MjModel.from_xml_path(str(OUT.parent/'pickup.xml'))
        old = model.body_mass.copy()
        for fill, expected in ((0., 0.), (.2, .4), (1., 1.), (0., 0.)):
            grounds(model, fill)
            self.assertAlmostEqual(model.geom('grounds').rgba[3], expected)
        self.assertEqual(model.geom('grounds').contype[0], 0)
        self.assertEqual(model.geom('grounds').conaffinity[0], 0)
        np.testing.assert_array_equal(model.body_mass, old)
        for bad in (-1., float('nan'), 2.):
            with self.assertRaises(ValueError):
                grounds(model, bad)

    def test_both_eyes_show_coffee_after_fill(self):
        model = mj.MjModel.from_xml_path(str(OUT.parent/'pickup.xml'))
        q = model.qpos0.copy()
        q[model.joint('head_pitch_joint').qposadr.item()] = .82
        with rig(np.zeros(5)) as capture:
            empty = capture(q, 0.)
            full = capture(q, 1.)
            reset = capture(q, 0.)
        changes = np.max(abs(full.astype(int)-empty), axis=-1) > 8
        self.assertTrue((changes.sum((1, 2)) > 50).all())
        np.testing.assert_allclose(empty, reset, atol=2, rtol=0.)


class Push(unittest.TestCase):
    def test_torso_only_exact_impulse(self):
        model = mj.MjModel.from_xml_path(str(OUT.parent/'pickup.xml'))
        d = mj.MjData(model)
        task = TorsoPush(5, 100, -35., 7.)
        self.assertEqual(TorsoPush.from_array(task.array()), task)
        forces = []
        for i in range(130):
            task.apply(d.xfrc_applied[model.body('torso_link').id], i)
            forces.append(d.xfrc_applied.copy())
        forces = np.stack(forces)
        self.assertFalse(forces[:, model.body('basket').id].any())
        self.assertFalse(forces[:5].any() or forces[105:].any() or forces[:, :, 2:].any())
        np.testing.assert_allclose(forces.sum((0, 1))*.001, [-3.5, .7, 0., 0., 0., 0.])
        for args in [(-1, 10, 4., 4.), (20, 0, 1., 1.), (0, 1, np.inf, 0.), (20, 10, 0., 0.)]:
            with self.assertRaises(ValueError):
                TorsoPush(*args)

    def test_upper_body_links_and_recorded_push(self):
        model = mj.MjModel.from_xml_path(str(OUT.parent/'pickup.xml'))
        d = mj.MjData(model)
        for name, link in [('head', 'head_yaw_link'), ('left_arm', 'left_wrist_roll_link'),
                           ('right_arm', 'right_wrist_roll_link')]:
            task = RobotPush(1, 2, -12., 0., name)
            self.assertEqual(task.link, link)
            idx = model.body(task.link).id
            for i in range(4):
                task.apply(d.xfrc_applied[idx], i)
                expected = np.zeros_like(d.xfrc_applied)
                if i in (1, 2):
                    expected[idx, 0] = -12.
                np.testing.assert_array_equal(expected, d.xfrc_applied)
            log = dict(robot_target=np.array(name), robot_push=task.array(), robot_force=np.zeros((4, 6)))
            self.assertEqual(recorded_push(log)[0], task)
            with self.assertRaises(ValueError):
                recorded_push(dict(log, torso_push=task.array()))
        with self.assertRaises(ValueError):
            RobotPush(100, 10, 5., 0., 'basket')

    def test_balance_not_claimed_on_truncation(self):
        m = mj.MjModel.from_xml_path(str(OUT.parent/'pickup.xml'))
        q = np.tile(m.qpos0, (2300, 1))
        self.assertIsNone(balance(m, q[:600], 100, 100)['recovered'])
        q[100:250, 3:7] = [np.cos(.025), np.sin(.025), 0., 0.]
        metrics = balance(m, q, 100, 100)
        self.assertAlmostEqual(metrics['torso_deviation_deg'], np.rad2deg(.05), places=4)
        self.assertEqual(metrics['recovery_ms'], 50)

    def test_fast_sensor_inputs_and_limits(self):
        packet = SimpleNamespace(imu=np.zeros((2, 10)), touch=np.zeros((2, 33)))
        policy = Reflex(np.ones(SIZE))
        cmd = np.zeros(45)
        np.testing.assert_array_equal(policy.apply(packet, cmd), cmd)
        packet.touch[0, 3] = 50.
        np.testing.assert_array_equal(policy.apply(packet, cmd), cmd)
        response = policy.apply(packet, cmd)
        self.assertTrue(response[AXES[-4:]].any())
        self.assertFalse(response[AXES[:6]].any())
        packet.imu[:, 4:6] = 10.
        for _ in range(97):
            actual = policy.apply(packet, cmd)
            self.assertTrue((abs(actual[AXES]) <= LIMIT).all())
        self.assertEqual(len(policy.trace), 50)
        self.assertTrue(actual[AXES[:6]].any())
        self.assertFalse(cmd.any())
        self.assertFalse(Reflex(np.zeros(SIZE)).apply(packet, cmd).any())
