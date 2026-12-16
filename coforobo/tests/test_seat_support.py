"""Robot-local control: no scene state or judge signals in the feedback law."""
import unittest
from types import SimpleNamespace

import numpy as np

from coforobo.control.proprio import Packet
from coforobo.control.seat_support import SeatSupport
from coforobo.scripts.mjlab_windows import dose_metrics


def sample(loads=(13.,8.,6.),right=(0.,0.,1.)):
    touch = np.zeros((2,33))
    touch[:,[0,7,14]] = [loads,right]
    imu = np.zeros((2,10))
    imu[:,0] = 1.
    return Packet(np.zeros(45),np.zeros(45),np.zeros(45),imu,touch)


class SeatSupportTest(unittest.TestCase):
    def test_dose_diagnostics_only_measure_filling(self):
        c = SimpleNamespace(trace={'dose':[0.]})
        self.assertIsNone(dose_metrics(c))
        c.model = SimpleNamespace(joint=lambda name: SimpleNamespace(qposadr=[1]))
        c.data = SimpleNamespace(site=lambda name: SimpleNamespace(xpos=np.zeros(3)))
        q = np.zeros((4,8))
        q[:,4] = 1.
        q[1,4:6] = [np.cos(.01),np.sin(.01)]
        c.trace = dict(dose=[0.,.5,1.,1.],fork_n=[0.,2.,1.,0.],qpos=q,
                       basket_xyz=np.array([[.1,0.,0.],[.002,0.,0.],[.001,0.,0.],[.1,0.,0.]]),
                       grip_n=np.ones((4,3)),fork_pads_n=np.ones((4,2)))
        stats = dose_metrics(c)
        assert stats is not None
        self.assertEqual((stats['first_tick'],stats['last_tick']),(2,3))
        self.assertEqual(stats['min_fork_n'],1.)
        self.assertEqual(stats['max_distance_mm'],2.)
        self.assertAlmostEqual(stats['max_tilt_deg'],np.rad2deg(.02))

    def test_requires_grip_and_extended_index_contact(self):
        arm = np.zeros(7)
        curled = sample()
        curled.q[SeatSupport.index_joint] = 1.4
        for packet in (sample(right=(0.,0.,0.)), sample(loads=(0.,8.,6.)),
                       sample(right=(2.,2.,1.)),curled):
            control = SeatSupport(.4)
            for _ in range(150):
                self.assertEqual(control.update(packet,arm),0.)
        for bound in (np.nan,-.1,0.,.61):
            with self.assertRaises(ValueError):
                SeatSupport(bound)

    def test_bounded_causal_preload_and_release(self):
        control = SeatSupport(.4)
        arm = np.zeros(7)
        packet = sample()
        offsets = [control.update(packet,arm) for _ in range(500)]
        self.assertFalse(any(offsets[:30]))
        self.assertGreater(offsets[-1],.00039)
        self.assertLessEqual(max(offsets),.0004)
        self.assertLessEqual(float(np.max(np.abs(np.diff(offsets)))),4.00001e-6)
        # Release when the nominal wrist moves away, not at a fixed episode time.
        arm[0] += .003
        for _ in range(500):
            control.update(packet,arm)
        self.assertIsNone(control.hold)
        self.assertLess(control.offset,1.e-6)

    def test_balance_setpoint_and_invalid_observations(self):
        arm = np.zeros(7)
        earlier = SeatSupport(.55,6.)
        later = SeatSupport(.55,4.)
        packet = sample(loads=(13.,9.,4.))
        for _ in range(500):
            earlier.update(packet,arm)
            later.update(packet,arm)
        self.assertGreater(earlier.offset,.00025)
        self.assertLess(later.offset,.000001)
        packet.touch[0,0] = np.nan
        with self.assertRaises(ValueError):
            earlier.update(packet,arm)
        with self.assertRaises(ValueError):
            SeatSupport(.55,7.)

    def test_symmetric_filter_is_explicit(self):
        slow = SeatSupport(.6)
        fast = SeatSupport(.6,slow_release=False)
        arm = np.zeros(7)
        for packet in [sample()]*300+[sample(loads=(13.,11.,3.))]*120:
            for ctrl in (slow,fast):
                ctrl.update(packet,arm)
        self.assertAlmostEqual(fast.peak,slow.peak)
        self.assertGreater(slow.offset,fast.offset)

    def test_support_redistribution_reduces_demand(self):
        control = SeatSupport(.4)
        arm = np.zeros(7)
        for _ in range(250):
            control.update(sample(),arm)
        peak = control.offset
        supported = sample(loads=(13.,10.,4.),right=(0.,0.,0.))
        for _ in range(100):
            control.update(supported,arm)
        self.assertGreater(control.offset,.75*peak)
        for _ in range(1600):
            control.update(supported,arm)
        self.assertIsNotNone(control.hold)
        self.assertLess(control.offset,.05*peak)
