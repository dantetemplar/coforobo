"""Independent checks of the optional thumb-driven wrist servo."""
import unittest

import mujoco as mj
import numpy as np

from coforobo.world.h2_servo import Servo
from coforobo.world.robot import OUT, ROBOT

XML = OUT / 'wbc_pickup_h2.xml'


@unittest.skipUnless(ROBOT == 'h2' and XML.exists(), 'run make pickup first')
class ComplianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Robot-only model: it has no mechanism to access the tool or station.
        cls.m = mj.MjModel.from_xml_path(str(XML))
        assert cls.m.nq == 52

    def test_limit_and_recovery(self):
        with self.assertRaises(ValueError):
            Servo(self.m, 3.)
        servo = Servo(self.m, 1.)
        desired = np.zeros(45)
        q = self.m.qpos0.copy()
        thumb = servo.pos[servo.thumb]
        for perturbation in (.05, -.002):
            q[thumb] = perturbation
            servo.compliance(desired, q)
            self.assertEqual(0., servo.relief)
        q[thumb] = -.02
        for _ in range(500):
            servo.compliance(desired, q)
            self.assertLessEqual(servo.relief, .001)
        self.assertAlmostEqual(servo.relief, .001, delta=1e-7)
        q[thumb] = 0.
        servo.compliance(desired, q)
        self.assertGreater(servo.relief, .00098)
        for _ in range(1500):
            servo.compliance(desired, q)
        self.assertLess(servo.relief, 1e-8)

    @unittest.skipUnless((OUT / 'night/wrist_observer_v1.npz').exists(), 'fit wrist observer first')
    def test_learned_observer_uses_only_robot_encoders(self):
        from coforobo.world.wrist_observer import CHECKPOINT, WristObserver, samples
        observer = WristObserver(CHECKPOINT)
        with self.assertRaisesRegex(ValueError, 'nonzero'):
            Servo(self.m, observer=observer)
        servo = Servo(self.m, 1., observer=observer)
        target, actual, reference = samples(OUT / 'night/warp_stream_v1.npz')
        index = reference.argmax()
        self.assertEqual(observer.fraction(target[0], actual[0]), 0.)
        demand = observer.fraction(target[index], actual[index])
        self.assertGreater(demand, .5)
        self.assertLessEqual(demand, 1.)
        with self.assertRaises(ValueError):
            observer.estimate(target[0], np.full(7, np.nan))
        with self.assertRaises(ValueError):
            observer.estimate(target[0], np.zeros(8))
        # No tool, station, contacts, prior pose or measured forces in the robot model.
        joints = slice(servo.thumb, servo.thumb+7)
        command = np.zeros(45)
        state = self.m.qpos0.copy()
        command[joints] = target[index]
        state[servo.pos[joints]] = actual[index]
        for _ in range(500):
            servo.compliance(command, state)
        self.assertAlmostEqual(servo.relief, demand*.001, delta=1e-7)

    def test_yaw_damping_is_dissipative_and_local(self):
        model = self.m
        nominal, extra = Servo(model), Servo(model, yaw_damping=1.5)
        q = model.qpos0.copy()
        zero = np.zeros(model.nu)
        velocity = np.zeros(model.nv)
        for rate in [-.2, 0., .2]:
            velocity[extra.vel[extra.waist]] = rate
            inputs = (zero, zero, q, velocity, np.zeros_like(velocity))
            delta = extra.command(*inputs) - nominal.command(*inputs)
            self.assertEqual(np.count_nonzero(delta), int(rate != 0))
            torque = delta[extra.waist]*extra.kp[extra.waist]
            self.assertAlmostEqual(torque, -1.5*rate*extra.kv[extra.waist])
            self.assertLessEqual(torque*rate, 0.)
        with self.assertRaises(ValueError):
            Servo(model, yaw_damping=-1.)

    def test_lead_only_for_descending_closed_hand(self):
        servo = Servo(self.m, descent_lead_ms=38.)
        target = np.zeros(45)
        z = 1.2
        for _ in range(10):
            z -= .0002
            servo.anticipate_descent(target, z)
        self.assertEqual(0., servo.lead)
        target[servo.thumb+1] = .129
        for _ in range(300):
            z -= .00002
            servo.anticipate_descent(target, z)
            self.assertLessEqual(servo.lead, .0004)
        self.assertGreater(servo.lead, .00039)
        for _ in range(500):
            z += .00002
            servo.anticipate_descent(target, z)
        self.assertLess(servo.lead, 1e-8)
        with self.assertRaises(ValueError):
            Servo(self.m, descent_lead_ms=61.)

    def test_only_left_arm_backs_off(self):
        m = self.m
        servo = Servo(m, 1.)
        default = Servo(m)
        desired = np.zeros(m.nu)
        desired[17:24] = [-.93, 1.26, -1.68, .06, .68, -.49, .67]
        state = mj.MjData(m)
        state.qpos[servo.pos] = desired
        state.qpos[servo.pos[servo.thumb]] -= .011
        args = (desired, np.zeros_like(desired), state.qpos, state.qvel, np.zeros(m.nv))
        before = default.command(*args)
        for _ in range(400):
            servo.compliance(desired, state.qpos)
        after = servo.command(*args)
        static = np.r_[0:17, 24:45]
        np.testing.assert_array_equal(before[static], after[static])
        wrist = state.body('left_hand_mount')
        positions = []
        for control in (before, after):
            state.qpos[servo.pos] = control
            mj.mj_kinematics(m, state)
            positions.append(wrist.xpos.copy())
        delta = positions[1] - positions[0]
        self.assertGreater(delta[2], .0009)
        self.assertLess(np.linalg.norm(delta[:2]), .00005)
