"""Local powder mechanics, aperture geometry and release policy boundaries."""

from __future__ import annotations

import unittest

import mujoco as mj
import numpy as np

from coforobo.env.demo import reset_scene
from coforobo.env.powder import BORE, CROWN, Batch, Powder
from coforobo.env.tamp_scene import scene
from coforobo.teacher.press_motion import Stroke
from coforobo.teacher.press_net import RIGHT, PressureHistory


class PowderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = scene(reset_scene(854221), powder=Powder(Batch.sample(1)))

    def test_surface_and_load_path(self) -> None:
        m = self.model
        self.assertAlmostEqual(m.body('basket').mass.item(), .380)
        self.assertAlmostEqual(m.body('tamper').mass.item(), .294)
        self.assertEqual(m.neq, 0)
        self.assertAlmostEqual(BORE-m.geom('tamper_base').size[0], .0011)
        powder = Powder(Batch.sample(854221))
        first = m.geom('bed_0').id
        for i in range(7):
            self.assertEqual(m.geom(f'bed_{i}').id, first+i)
        powder.apply(m, 1.)
        top = m.geom_pos[first:first+7, 2]+m.geom_size[first:first+7, 0]
        np.testing.assert_allclose(top, powder.initial, atol=1e-8)
        self.assertTrue((top <= CROWN).all())
        # Collision fixture: just below the lip, clear in the centre and blocked off-axis.
        for offset in (0., .0008, .0015):
            d = mj.MjData(m)
            d.qpos[60:63] = d.qpos[53:56]+[offset, 0., .011]
            for fill in (0., 1.):
                powder.apply(m, fill)
                mj.mj_forward(m, d)
                touching = [m.geom(int(g)).name for c in d.contact if m.geom('tamper_base').id in c.geom for g in c.geom]
                self.assertEqual(any(g.startswith('rim') for g in touching), offset > .0011)
                self.assertEqual(any(g.startswith('bed_') for g in touching), bool(fill))

    def test_independent_hardening_and_dose(self) -> None:
        flat = Batch.sample(82, flat=True)
        sloped = Batch.sample(82)
        self.assertAlmostEqual(flat.profile().sum(), sloped.profile().sum())
        self.assertGreater(np.ptp(sloped.profile()), .0001)
        p = Powder(sloped)
        force = np.array([4., 0., 0., 0., 0., 0., 0.])
        d0 = p.advance(force)
        self.assertEqual(np.count_nonzero(d0), 1)
        self.assertGreater(d0[0], 0.)
        for _ in range(10):
            np.testing.assert_array_equal(p.advance(np.zeros(7)), d0)
        for _ in range(250):
            p.advance(force)
        self.assertTrue((p.depth <= p.stroke).all())
        previous = p.depth.copy()
        self.assertLess((p.advance(force)-previous)[0], d0[0])
        with self.assertRaises(ValueError):
            p.apply(self.model, 1.5)

    def test_sensor_only(self) -> None:
        tau, cells = np.zeros(45), np.zeros((2, 33))
        history = PressureHistory()
        self.assertEqual(len(RIGHT), 14)
        self.assertFalse(history.read(tau, cells).any())
        tau[0], cells[0, 0] = 50., 15.
        self.assertFalse(history.read(tau, cells).any())
        tau[RIGHT[0]], cells[1, 0] = 2., 12.
        features = history.read(tau, cells)
        self.assertEqual(features.shape, (40,))
        self.assertTrue(features[0] and features[14])
        tau[RIGHT[0]] = np.nan
        with self.assertRaises(ValueError):
            history.read(tau, cells)

    def test_continuous_braking(self) -> None:
        path = np.repeat(np.arange(59)[:, None], 67, axis=1)*.00028
        stroke = Stroke(path, 13.)
        for n in (1, 80, 1100, len(stroke.down)):
            brake, up = stroke.release(n)
            full = np.vstack([stroke.down[:n], brake, up])
            np.testing.assert_allclose(full[0], full[-1])
            self.assertLess(abs(np.diff(full[:, 0])).max(), .000014)
            self.assertLess(abs(np.diff(full[:, 0], n=2)).max(), .0000003)
