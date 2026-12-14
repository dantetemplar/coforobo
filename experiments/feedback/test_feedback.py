"""Checks for isolated H2 telemetry, causal fusion and planted-base estimation."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from experiments.common.estimator import StandingH2
from experiments.common.fusion import Fusion, Memory, WEIGHTS, features
from experiments.common.policy import ROOT
from coforobo_h2 import resources as h2_resources
from experiments.common.proprio import BODY, HANDS, IMUS, Packet, SensorBus, actuator_map, imu_offsets, instrument


class SensorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = instrument(mj.MjSpec.from_file(str(ROOT/'out/pickup.xml'))).compile()

    def setUp(self):
        self.bus = SensorBus(self.model)
        self.d = mj.MjData(self.model)
        with np.load(ROOT/'out/night/warp_stream_v1.npz') as run:
            self.d.qpos[:52] = run['qpos_before'][0, :52]
        mj.mj_step1(self.model, self.d)

    def test_order_matches_vendor_and_runtime(self):
        sensors = ET.parse(h2_resources.H2_MJCF).find('sensor')
        for kind in ('jointpos', 'jointvel', 'jointactuatorfrc'):
            self.assertTupleEqual(tuple(node.get('joint') for node in sensors.findall(kind)), BODY)
        self.assertEqual(len(HANDS), 14)
        ids = actuator_map(self.model)
        self.assertEqual(ids.tolist(), [*range(15), 29, 30, *range(15, 22), *range(31, 38),
                                        *range(22, 29), 38, 39, 40, 43, 44, 41, 42])
        np.testing.assert_array_equal(self.bus.read(self.d.sensordata).q[ids], self.d.qpos[7:52])
        self.assertEqual(self.model.nsensordata, 155)
        np.testing.assert_allclose([self.model.site(k).pos for k in IMUS], imu_offsets())

    def test_sdk_no_padding_no_synthetic_ddq(self):
        imu = SimpleNamespace(quaternion=[1., 0., 0., 0.], gyroscope=[1., 2., 3.], accelerometer=[0., 0., 9.81])
        def message(indices):
            motors = [SimpleNamespace(q=i, dq=2*i, tau_est=-i) for i in indices]
            return SimpleNamespace(imu_state=imu, motor_state=motors)
        args = (message(range(35)), imu, message(range(31, 38)), message(range(38, 45)), np.zeros((2, 33)))
        p = Packet.from_sdk(*args)
        np.testing.assert_array_equal(p.q, np.arange(45))
        np.testing.assert_array_equal(p.dq, 2*p.q)
        np.testing.assert_array_equal(p.tau, -p.q)
        with self.assertRaises(ValueError):
            Packet.from_sdk(message(range(29)), *args[1:])
        with self.assertRaises(ValueError):
            replace(p, tau=np.full(45, np.nan))
        with self.assertRaises(ValueError):
            replace(p, imu=np.zeros((2, 10)))

    def test_previous_torque_and_acceleration_not_current_command(self):
        d = self.d
        d.ctrl[:] = d.qpos[7:52]
        d.ctrl[20] += .005
        mj.mj_step2(self.model, d)
        self.assertEqual(self.bus.read(d.sensordata).tau[18], 0.)
        self.bus.latch(d.sensordata, np.ones((2, 33)))
        p = self.bus.read(d.sensordata)
        np.testing.assert_allclose(p.tau[actuator_map(self.model)], d.qfrc_actuator[6:51])
        self.assertGreater(abs(p.tau[18]), .01)
        d.ctrl[:] = 0.
        mj.mj_forward(self.model, d)
        next_packet = self.bus.read(d.sensordata)
        np.testing.assert_array_equal(p.tau, next_packet.tau)
        np.testing.assert_array_equal(p.imu[:, 7:], next_packet.imu[:, 7:])
        self.bus.reset()
        self.assertFalse(self.bus.read(d.sensordata).touch.any())

    def test_waist_motion_is_not_base_motion(self):
        self.d.qpos[19:22] = [.1, .18, -.21]
        self.d.qvel[18:21] = [.43, .2, -.01]
        self.d.qvel[3:6] = [.12, -.14, .03]
        mj.mj_step1(self.model, self.d)
        p = self.bus.read(self.d.sensordata)
        self.assertGreater(np.linalg.norm(p.imu[0, 4:7]-p.imu[1, 4:7]), .1)
        base = StandingH2().update(p)
        np.testing.assert_allclose(base.qvel[3:6], self.d.qvel[3:6], atol=1e-10)
        imu = p.imu.copy()
        imu[1, :4] *= -1
        same = StandingH2().update(replace(p, imu=imu))
        np.testing.assert_allclose(same.qpos[:7], base.qpos[:7], atol=1e-10)
        imu[1, :4] = [0., 1., 0., 0.]
        with self.assertRaisesRegex(ValueError, 'Inconsistent'):
            StandingH2().update(replace(p, imu=imu))

    def test_no_hidden_base_position_or_fixture_input(self):
        p = self.bus.read(self.d.sensordata)
        self.d.qpos[:3] += [1., 2., 3.]
        self.d.qpos[52:56] += [.003, .1, .2, .4]
        mj.mj_step1(self.model, self.d)
        shifted = self.bus.read(self.d.sensordata)
        for field in Packet.__annotations__:
            np.testing.assert_allclose(getattr(p, field), getattr(shifted, field), atol=1e-10)
        a, b = StandingH2().update(p), StandingH2().update(shifted)
        np.testing.assert_allclose(a.qpos, b.qpos)

    def test_torque_residual_sign_and_hand_telemetry(self):
        p = self.bus.read(self.d.sensordata)
        a, b = StandingH2(), StandingH2()
        a.update(p)
        b.update(p)
        tau = p.tau.copy()
        tau[18] += 1.
        a.update(p)
        b.update(replace(p, tau=tau))
        self.assertAlmostEqual(b.residual[20]-a.residual[20], -.04)
        self.assertGreater(np.linalg.norm(a.wrench[0]-b.wrench[0]), 0.)
        tau[31:] += .1
        dq = p.dq.copy()
        dq[31:] = .02
        x = features(replace(p, tau=tau, dq=dq), a.wrench)
        np.testing.assert_allclose(x[3:10], .2)
        np.testing.assert_allclose(x[10:17], .4)

    @unittest.skipUnless(WEIGHTS.is_file(), 'fit observer first')
    def test_only_trained_increment_changes_on_identical_input(self):
        hand = np.zeros(7)
        hand[1] = .129
        sensors = self.bus.read(self.d.sensordata)
        touch = np.zeros((2, 33))
        touch[0, [5, 12, 19]] = [16., 9., 5.]
        packet = replace(sensors, touch=touch)
        off, on = Fusion(enabled=False), Fusion()
        for _ in range(100):
            outputs = []
            for policy in (off, on):
                policy.observe(packet, np.zeros((2, 6)))
                policy.estimate_N = 13.  # isolate the pressure-gated actuator path
                outputs.append(policy.fraction(hand, hand))
        self.assertAlmostEqual(off.extra_mm, 0.)
        self.assertGreater(on.extra_mm, 0.)
        self.assertLessEqual(on.extra_mm, .28)
        self.assertAlmostEqual((outputs[1]-outputs[0])*1.4, on.extra_mm)

    @unittest.skipUnless(WEIGHTS.is_file(), 'fit observer first')
    def test_fusion_cannot_act_twice_or_without_touch(self):
        p = self.bus.read(self.d.sensordata)
        fusion = Fusion()
        hand = np.zeros(7)
        hand[1] = .129
        fusion.observe(p, np.zeros((2, 6)))
        fusion.estimate_N = 15.
        fusion.fraction(hand, hand)
        self.assertEqual(fusion.extra_mm, 0.)
        with self.assertRaisesRegex(ValueError, 'Missing'):
            fusion.fraction(hand, hand)
        memory = Memory()
        np.testing.assert_array_equal(memory.encode(np.ones(32)), Memory().encode(np.ones(32)))
