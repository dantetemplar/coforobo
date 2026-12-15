"""Physical smoke tests for the new free tools and coffee-only load path."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import cast

import mujoco as mj
import numpy as np

from coforobo.control.proprio import Packet
from coforobo.control.touch import TouchPolicy
from coforobo.env.demo import reset_scene
from coforobo.env.tamp_scene import PATCHES, STROKE, TOP, TampFusion, compact, scene, surface


class TampTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = scene(reset_scene(713841))

    def setUp(self) -> None:
        surface(self.model, 0., 0.)

    def test_equipment(self) -> None:
        m = self.model
        self.assertEqual((m.nq, m.neq), (67, 0))
        for name, joint, mass in [('basket', 'portafilter', .38), ('tamper', 'tamper_free', .294)]:
            self.assertAlmostEqual(m.body(name).mass.item(), mass)
            self.assertEqual(m.joint(joint).type.item(), mj.mjtJoint.mjJNT_FREE)
        for name in ('pf_screen', 'pf_handle', 'pf_basket_wall', 'tamper_walnut', 'tamper_steel'):
            self.assertGreater(m.mesh(name).vertnum.item(), 0)
        self.assertEqual(m.geom('tamper_base').size[0], .029)

    def contact(self, fill: float, z: float, offset: float = 0., depth: float = 0.) -> list[str]:
        # Independent collision fixture, never used to place the tool in an episode.
        m = self.model
        d = mj.MjData(m)
        d.qpos[60:63] = d.qpos[53:56]+[offset, 0., z]
        pose = d.qpos.copy()
        surface(m, fill, depth)
        mj.mj_forward(m, d)
        np.testing.assert_array_equal(pose, d.qpos)
        contacts = []
        for c in d.contact:
            a, b = [m.geom(g).name for g in c.geom]
            if 'tamper_base' in (a, b):
                contacts.append(a if b == 'tamper_base' else b)
        return contacts

    def test_only_coffee_blocks_flat_face(self) -> None:
        for dose in (0., .5):
            self.assertFalse(self.contact(dose, TOP-.0001))
        self.assertEqual(set(self.contact(1., TOP-.0001)), {f'bed_{i}' for i in range(PATCHES)})
        self.assertFalse(self.contact(1., TOP-.0001, depth=STROKE))
        self.assertEqual(len(self.contact(1., TOP-STROKE-.0001, depth=STROKE)), PATCHES)
        self.assertTrue(any(x.startswith('rim') for x in self.contact(1., .0115, offset=.003)))

    def test_no_settlement_from_time_or_tool_weight(self) -> None:
        self.assertEqual(compact(0., .294*9.81), 0.)
        depth = compact(0., 12.)
        self.assertTrue(0 < depth < STROKE)
        self.assertEqual(compact(depth, 0.), depth)
        self.assertEqual(compact(STROKE, 80.), STROKE)
        with self.assertRaises(ValueError):
            surface(self.model, 1., STROKE+.001)

    def test_original_button_guard(self) -> None:
        policy = TampFusion()
        q = np.zeros(45)
        policy.packet = cast(Packet, SimpleNamespace(q=q))
        self.assertEqual(policy.index_limit(), 6.)
        q[policy.index_joint] = 1.5
        self.assertGreater(policy.index_limit(), 6.)
        self.assertEqual(TouchPolicy(lambda: np.zeros(33)).index_limit(), 6.)
