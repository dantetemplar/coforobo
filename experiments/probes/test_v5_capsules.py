"""Offline regression tests for the isolated capsule experiment."""
import unittest
from itertools import product

import mujoco as mj
import numpy as np
from coforobo_h2 import drives

from coforobo.env.bare import BareStation
from experiments.probes.v5_capsules import compare, inset, variant


class Capsules(unittest.TestCase):
    def test_inset(self):
        corners = np.array(list(product((-1.,1.),repeat=3)))*[1.,2.,4.]
        a,b,r = inset(corners)
        self.assertAlmostEqual(r,1.)
        for p in (a,b):
            self.assertTrue((abs(p)+r<=[1.,2.,4.]).all())

    def test_missing_extra_and_normal(self):
        n = np.array([1.,0.,0.])
        ref = {(0,'hand','wood'):(-.001,n),(1,'hand','wood'):(-.001,n)}
        alt = {(0,'hand','wood'):(-.003,-n),(2,'hand','wood'):(-.001,n)}
        result = compare(ref,alt)['hand/wood']
        self.assertEqual(result,dict(ref=2,miss=1,extra=1,depth_mm=2.,angle_deg=180.))

    def test_collision_only(self):
        station = BareStation.draw(4217)
        m,bed = station.build()
        drives.apply(m)
        bed.apply(m,0.)
        before = m.geom_type.copy()
        proxy = variant(station,m,'both')
        np.testing.assert_array_equal(m.geom_type,before)
        for name in ('mat','rim','basket_base','tamper_base','handle','fork','cap'):
            for attr in ('type','size','pos','quat','dataid'):
                np.testing.assert_array_equal(getattr(m.geom(name),attr),getattr(proxy.geom(name),attr))
        for name in ('sleeve_11','wood_7','palm_band_5','finger_pad'):
            self.assertEqual(m.geom(name).type.item(),mj.mjtGeom.mjGEOM_MESH)
            self.assertIn(proxy.geom(name).type.item(),(mj.mjtGeom.mjGEOM_CAPSULE,mj.mjtGeom.mjGEOM_SPHERE))
