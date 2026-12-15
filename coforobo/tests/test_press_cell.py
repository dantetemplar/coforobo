"""Mechanical regression checks for the revised basket and palm contact."""

from __future__ import annotations

import unittest

import mujoco as mj
import numpy as np

from coforobo.audit.check_shell import mesh_arrays
from coforobo.env.bed import FLOOR, ZONE
from coforobo.env.cell import Domain
from coforobo.env.press_cell import AREA, DOSE, LIP, PATCH_AREA, Grounds, Station


class PressMechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.domain = Station.draw(831091)
        cls.m, _ = cls.domain.build()

    def dose(self, grams: float = 18) -> Grounds:
        g = Grounds(self.domain.batch, dose=grams*.001, bulk=290)
        for i in range(1, 351):
            g.transport(i/350, [.001, .001], [0., 0., -9.81], 0.)
        return g

    def test_mass_and_density(self) -> None:
        g = self.dose()
        self.assertAlmostEqual(g.mass.sum(), DOSE*(1-g.lost), places=11)
        initial = g.surface()
        g.advance(np.zeros(7))
        np.testing.assert_array_equal(initial, g.surface())
        g.advance(np.r_[5., np.zeros(6)])
        self.assertLess(g.surface()[ZONE == 0].mean(), initial[ZONE == 0].mean())
        np.testing.assert_array_equal(g.surface()[ZONE != 0], initial[ZONE != 0])
        measured = (g.surface()-FLOOR)*g.density*AREA/len(g.h)
        self.assertAlmostEqual(measured.sum(), g.mass.sum(), places=11)

    def test_hardening_and_dose_dependence(self) -> None:
        def compressed(grams: float, force: float) -> np.ndarray:
            g = self.dose(grams)
            for i in range(500):
                g.advance(force*PATCH_AREA/AREA)
            z = g.surface().mean()
            g.advance(np.zeros(7))
            self.assertEqual(g.surface().mean(), z)
            return z
        light = compressed(18, 17.)
        firm = compressed(18, 90.)
        heavy = compressed(18, 160.)
        self.assertGreater(light, firm)
        self.assertGreater(firm, heavy)
        self.assertGreater(light-firm, firm-heavy)
        self.assertGreater(firm-compressed(16, 90.), .001)

    def test_mechanical_profile(self) -> None:
        m = self.m
        self.assertEqual((m.nq, m.neq, m.nu), (67, 0, 45))
        self.assertAlmostEqual(m.body('tamper').mass.item(), .294)
        self.assertAlmostEqual(m.body('basket').mass.item(), .38)
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        g = m.geom('basket_wall').id
        v = mesh_arrays(m, g)[0] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]-d.body('basket').xpos
        self.assertAlmostEqual(v[:, 2].max(), LIP, places=7)
        self.assertAlmostEqual(np.ptp(v[:, 2]), .0245, places=7)
        self.assertAlmostEqual(m.geom('rim').pos[2]+m.geom('rim').size[2], LIP)
        self.assertGreater(m.geom('palm_band_5').contype[0], 0)
        for offset in (0., .001):
            d.qpos[60:63] = d.qpos[53:56]+[offset, 0., -.011]
            mj.mj_forward(m, d)
            pairs = [{m.geom(g).name for g in c.geom} for c in d.contact]
            rim_hit = any('tamper_base' in pair and any(s.startswith('rim') for s in pair) for pair in pairs)
            self.assertEqual(rim_hit, bool(offset))

    def test_legacy_unchanged(self) -> None:
        m, _ = Domain.draw(831091).build()
        self.assertAlmostEqual(m.geom('rim').pos[2]+m.geom('rim').size[2], .012)
        np.testing.assert_array_equal(m.body_mass, self.m.body_mass)
        np.testing.assert_array_equal(m.actuator_forcerange, self.m.actuator_forcerange)
