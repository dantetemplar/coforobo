"""CUDA stereo geometry, particles, and isolation of the physical model."""
import unittest
from unittest.mock import patch

import numpy as np

from coforobo.env.bare import BareStation
from coforobo.perception.stereo_rgbd import Eyes, Geometry
from coforobo.physics import backend, device_name
from coforobo.policy.pickup_bc import park


@unittest.skipUnless(backend()=='mjlab' and device_name().startswith('cuda:'),'needs CUDA ray casting')
class WarpStereoTest(unittest.TestCase):
    def test_calibration_and_overlay(self):
        import os
        from copy import copy

        m,bed = BareStation.draw(17876001).build(fixed=True)
        q = park(m)
        q[m.joint('head_pitch_joint').qposadr.item()] = .82
        g = Geometry()
        original = [a.copy() for a in (m.cam_quat,m.geom_rgba,m.geom_size,m.geom_contype)]
        with patch.dict(os.environ,COFOROBO_SENSOR='cpu'):
            ref = Eyes(copy(m),g,renderer='egl')
            try:
                z0,seg0 = ref.truth(q,bed.surface(),0.,0)
            finally:
                ref.close()
        eyes = Eyes(m,g,renderer='warp')
        try:
            z,seg = eyes.truth(q,bed.surface(),0.,0)
            self.assertGreater(float(np.mean(abs(z-z0)<.01)),.98)
            self.assertGreater(float(np.mean(seg==seg0)),.98)
            self.assertGreater(np.linalg.norm(eyes.data.camera('head_left').xpos),.1)
            empty = np.stack(eyes._render(q,bed.surface(),0.,0))
            h = np.full_like(bed.h,.012)
            full = np.stack(eyes._render(q,h,.5,1,particles=np.empty((0,4))))
            grains = np.array([[.39,.02,1.108,.003],[.398,.01,1.111,.002]])
            flying = np.stack(eyes._render(q,h,.5,1,particles=grains))
            self.assertGreater(np.count_nonzero(full!=empty),1000)
            self.assertGreater(np.count_nonzero(flying!=full),50)
            np.testing.assert_array_equal(empty,np.stack(eyes._render(q,bed.surface(),0.,0)))
            pair = eyes.pair(q,h,.5,1,1.,np.random.default_rng(42),grains)
            self.assertEqual(pair.shape,(2,g.height,g.match,3))
            mm = eyes.simulator_depth_mm(q,h,.5,1,grains)
            self.assertEqual(mm.shape,(g.height,g.width))
            self.assertEqual(mm.dtype,np.uint16)
            self.assertGreater(float(np.mean(mm>0)),.2)
            self.assertGreater(float(pair.std()),5.)
            for a,b in zip(original,(m.cam_quat,m.geom_rgba,m.geom_size,m.geom_contype),strict=True):
                np.testing.assert_array_equal(a,b)
        finally:
            eyes.close()
