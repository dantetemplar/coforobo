"""Profile collision regression tests. No learned checkpoints required."""

from __future__ import annotations

import unittest

import mujoco as mj
import numpy as np

from coforobo.env.demo import reset_scene
from coforobo.env.tamp_scene import scene
from coforobo.scene.tool_geometry import group, pieces
from coforobo.scene.tool_rig import Trials
from coforobo.scene.tools import portafilter


class ToolGeometry(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        pose = reset_scene(854221)
        cls.old = scene(pose)
        cls.model = scene(pose, refined=True)

    def test_free_mass_and_mechanics(self) -> None:
        m = self.model
        self.assertEqual((m.neq, m.nq, m.nu), (0, 67, 45))
        for field in ('body_mass', 'body_inertia', 'body_ipos', 'actuator_forcerange', 'actuator_gainprm'):
            np.testing.assert_array_equal(getattr(m, field), getattr(self.old, field))
        for name in ('tamper_knob', 'tamper_neck', 'handle'):
            g = m.geom(name)
            self.assertFalse(g.contype[0] or g.conaffinity[0])
        self.assertEqual(m.geom('finger_pad').type.item(), mj.mjtGeom.mjGEOM_MESH)
        for side in ('left', 'right'):
            for k in ('thumb_1', 'thumb_2', 'middle_1', 'index_1'):
                b = m.body(f'{side}_hand_{k}_link')
                contacts = [m.geom(j) for j in range(b.geomadr.item(), b.geomadr.item()+b.geomnum.item())
                            if m.geom_contype[j]]
                self.assertGreater(len(contacts), 1)
                self.assertTrue(all(g.type[0] == mj.mjtGeom.mjGEOM_MESH for g in contacts))

    def test_grip_grooves_are_not_bridged(self) -> None:
        middle = [v for v in pieces('handle') if (v @ portafilter.ALONG).min() <= .093 <= (v @ portafilter.ALONG).max()]
        self.assertEqual(len(middle), 1)
        # The old convex hull spanned ~14.2 mm radius here, rather than ~9.3 mm.
        self.assertLess(np.hypot(middle[0] @ portafilter.ACROSS, middle[0][:, 2]-.008).max(), .010)
        neck = [v for v in pieces('tamper') if v[:, 2].min() <= .034 <= v[:, 2].max()]
        self.assertEqual(len(neck), 1)
        self.assertLess(np.linalg.norm(neck[0][:, :2], axis=1).max(), .012)
        for k in ('handle', 'tamper'):
            self.assertTrue(all(len(v) >= 4 and np.isfinite(v).all() for v in pieces(k)))

    def test_open_hands_cannot_lift_tools(self) -> None:
        for side, wrist in [('left', [94, -74, 0]), ('right', [99, 75, 0])]:
            env = Trials(side, 1)
            xyz, _, _ = env.runs(np.r_[wrist, env.open])
            self.assertLess(xyz[:, :, 2].max(), 1.)

    def test_contact_group_identity(self) -> None:
        self.assertEqual(group('wood_4'), 'tamper_knob')
        self.assertEqual(group('sleeve_11'), 'handle')
        self.assertEqual(group('tamper_base'), 'tamper_base')
        self.assertEqual(group('mat'), 'mat')
