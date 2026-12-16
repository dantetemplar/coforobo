
from __future__ import annotations

import unittest
from dataclasses import replace

import mujoco as mj
import numpy as np

from coforobo.control.proprio import JOINTS
from coforobo.env.bed import FLOOR, MASK, Bed
from coforobo.env.cell import Domain
from coforobo.env.demo import reset_scene
from coforobo.env.disturb import LINKS
from coforobo.rendering import Eyes
from coforobo.teacher.tamp_teacher import grind_paths


def deposit(bed: Bed) -> None:
    for i in range(1, 351):
        bed.transport(i/350, [.002, 0.], [0., 0., -9.81], 0.)


class TestBed(unittest.TestCase):
    def test_conservation_and_press(self) -> None:
        b = Bed(Domain.draw(76001).batch)
        self.assertEqual(MASK.shape, (32, 32))
        self.assertTrue(np.all(b.surface() == FLOOR))
        deposit(b)
        self.assertGreater(b.initial[0], b.initial[4])
        self.assertAlmostEqual(b.initial.max(), b.surface().max(), places=12)
        h = b.h.copy()
        b.advance(np.zeros(7))
        np.testing.assert_array_equal(b.depth, 0.)
        b.advance(np.r_[6., np.zeros(6)])
        self.assertGreater(b.depth[0], 0)
        self.assertFalse(b.depth[1:].any())
        np.testing.assert_array_equal(b.h, h)
        from coforobo.env.bed import ZONE
        for i in range(7):
            self.assertAlmostEqual(b.surface()[ZONE == i].max(), b.initial[i]-b.depth[i], places=12)
        before = b.surface()
        b.advance(np.zeros(7))
        np.testing.assert_array_equal(before, b.surface())
        with self.assertRaises(ValueError):
            b.transport(1., [0., 0.], [0., 0., -9.81], 0.)

    def test_agitation_and_loss(self) -> None:
        b = Bed(Domain.draw(76002).batch)
        with self.assertRaises(ValueError):
            b.advance(np.ones(7))
        deposit(b)
        before = b.surface().std()
        for i in range(70):
            a = 1.5*np.exp(.3j*i)
            b.transport(1., [0., 0.], [a.real, a.imag, -9.81], 1.5)
        self.assertLess(b.surface().std(), before)
        old = b.lost
        for i in range(50):
            b.transport(1., [0., 0.], [6., 0., -7.], 2.)
        self.assertGreater(b.lost, old+.02)
        self.assertAlmostEqual(b.h.sum()/b.capacity+b.lost, 1., places=10)
        self.assertGreaterEqual(float(np.min(b.h)), 0.)


class TestCell(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.domain = Domain.draw(76001)
        cls.m, cls.b = cls.domain.build()
        cls.init = next(grind_paths(cls.m))[1][0]

    def test_seeds(self) -> None:
        for i in range(128):
            d = Domain.draw(i)
            np.testing.assert_equal(d.pose, reset_scene(i, vary_station=True))
            self.assertFalse(d.pulse)
            self.assertTrue((abs(np.array(d.park)-[.39, 0])+.029 < [.17, .127]).all())
            self.assertGreater(np.linalg.norm(np.subtract(d.park, d.pose[:2])), .075)
        for name in (*LINKS, 'basket', 'tamper'):
            x = Domain.draw(76001, stress=name)
            self.assertEqual(replace(x, pulse=()), self.domain)
            self.m.body(x.pulse[0])

    def test_free_reset_and_load_path(self) -> None:
        m = self.m
        self.assertEqual((m.neq, m.nq, m.nu, m.opt.timestep), (0, 67, 45, .001))
        self.assertEqual(set(JOINTS), {m.actuator(i).name for i in range(45)})
        d = mj.MjData(m)
        d.qpos[7:52] = self.init[7:52]
        d.ctrl[:] = d.qpos[7:52]
        from coforobo.physics import SplitStep
        physics = SplitStep()
        for _ in range(120):
            physics.begin(m,d)
            physics.finish(m,d)
        self.assertFalse(d.warning.number.any())
        for body, mass in [('basket', .380), ('tamper', .294)]:
            self.assertAlmostEqual(m.body(body).mass.item(), mass)
            self.assertEqual(m.jnt_type[m.body(body).jntadr.item()], mj.mjtJoint.mjJNT_FREE)
        forces = {}
        for i in range(d.ncon):
            c = d.contact[i]
            names = {m.geom(g).name for g in c.geom}
            if 'mat' in names:
                force = np.empty(6)
                mj.mj_contactForce(m, d, i, force)
                k, = names-{'mat'}
                forces[k] = forces.get(k, 0.)+force[0]
        self.assertGreater(forces['heel'], 0.)
        self.assertAlmostEqual(forces['basket_base']+forces['heel'], .380*9.81, delta=.01)
        self.assertAlmostEqual(forces['tamper_base'], .294*9.81, delta=.01)
        np.testing.assert_allclose(d.qpos[53:55], m.qpos0[53:55], atol=.00002)
        np.testing.assert_allclose(d.qpos[60:62], m.qpos0[60:62], atol=.00002)

    def test_visible_open_fork(self) -> None:
        from coforobo.audit.check_shell import mesh_arrays
        m = self.m
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        for name, sign in [('fork', 1), ('fork_b', -1)]:
            g = m.geom(name)
            self.assertTrue(g.contype[0] and g.rgba[3] == 1 and g.group[0] == 0)
            self.assertEqual(g.type[0], mj.mjtGeom.mjGEOM_MESH)
            v = mesh_arrays(m, g.id)[0] @ d.geom_xmat[g.id].reshape(3, 3).T
            v += d.geom_xpos[g.id]-d.body('grinder').xpos
            self.assertGreater((sign*v[:, 1]).min(), .01)
            self.assertAlmostEqual(v[:, 2].max(), .126)
            self.assertAlmostEqual(v[:, 0].min(), -.028)
            self.assertGreater(v[:, 0].max(), .041)
            self.assertLess(np.ptp(v[v[:, 0] < -.0279, 1]), .003)
        chrome = next(i for i in range(m.ngeom) if m.geom_dataid[i] == m.mesh('grinder_chrome').id
                      and m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH)
        xyz = mesh_arrays(m, chrome)[0] @ d.geom_xmat[chrome].reshape(3, 3).T
        xyz += d.geom_xpos[chrome]-d.body('grinder').xpos
        self.assertGreater(xyz[:, 2].min(), .17)  # No donor shelves or posts behind the new fork.

    def test_support_contacts_and_clearance(self) -> None:
        m = self.m
        d = mj.MjData(m)
        d.qpos[7:52] = self.init[7:52]
        mj.mj_forward(m, d)
        # Reset the basket alone in this isolated geometry test. The gap at
        # the parked fingers must survive the worst allowed grinder offset.
        pad = m.geom('fork_b').id
        for i in range(m.ngeom):
            if 'left_hand' in m.body(m.geom_bodyid[i]).name and m.geom_contype[i]:
                self.assertGreater(mj.mj_geomDistance(m, d, pad, i, .06, None), .006)
        for dz, wanted in [(.15195, {'fork', 'fork_b'}), (.153, set())]:
            d.qpos[53:56] = d.body('grinder').xpos+[0., 0., dz]
            mj.mj_forward(m, d)
            hits = set()
            for contact in d.contact:
                names = {m.geom(g).name for g in contact.geom}
                if 'basket_base' in names:
                    hits.update(names-{'basket_base'})
            self.assertEqual(hits, wanted)

    def test_record_without_fork_keeps_original_geometry(self) -> None:
        from dataclasses import asdict
        record = asdict(self.domain)
        del record['fork']
        old, _ = Domain.from_record(record).build()
        self.assertEqual(old.geom('fork').type[0], mj.mjtGeom.mjGEOM_BOX)
        self.assertAlmostEqual(old.geom('fork').size[0], .022)
        with self.assertRaisesRegex(ValueError, 'Unknown grinder fork'):
            Domain.from_record(dict(record, fork='unknown')).build()

    def test_camera_cue(self) -> None:
        eyes = Eyes(self.m)
        try:
            h = self.b.surface()
            off = eyes.frame(self.init, h, 0., 0)
            # Hold the exact same camera and material state, isolate just the run light.
            self.m.geom('run_lamp').rgba[:3] = [1., .73, .04]
            from coforobo.perception.head_camera import capture
            on = capture(eyes.view, eyes.data)
            delta = np.any(abs(on.rgb.astype(float)-off.rgb)>10, axis=-1).sum((1, 2))
            self.assertTrue(np.all(delta > 10), delta)
            self.assertAlmostEqual(np.linalg.norm(off.origins[0]-off.origins[1]), .06)
            self.assertEqual(off.rgb.shape, (2, 448, 544, 3))
        finally:
            eyes.close()
