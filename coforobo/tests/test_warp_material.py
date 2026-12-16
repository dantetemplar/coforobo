"""Conservation and native parity, including mixed orientations and transport reset."""
from copy import deepcopy
from unittest import TestCase, skipUnless

import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.env.bare import BareStation
from coforobo.env.bed import POINTS
from coforobo.env.press_cell import AREA, PATCH_AREA
from coforobo.physics import backend, device_name


@skipUnless(backend()=='mjlab','native reference run')
class WarpMaterial(TestCase):
    def test_batch_isolation_and_spill(self):
        from coforobo.env.warp_material import Transport
        rng = np.random.default_rng(42)
        seeds = [BareStation.draw(i).material() for i in (17876001,17876002,17876003)]
        solver = Transport(device_name(),len(seeds))
        h = rng.uniform(.033,.043,(len(seeds),len(POINTS)))
        gravity = np.array([[1.,2.,-7.],[5.,-4.,-1.],[0.,0.,-9.81]])
        for passes in (4,13,52,1,0):
            angular = None if passes==4 else rng.normal(size=(*h.shape,2))
            slopes = .34-.30*np.clip((.66-.25)/1.8,0.,1.) if angular is None else .46-.42*(.66-.28)/.8
            before = h.copy()
            escaped, flows = solver.relax(h,gravity,slopes,[bed.lip for bed in seeds],angular,passes)
            for i,bed in enumerate(seeds):
                bed.engine = 'native'
                bed.h[:] = before[i]
                bed.flow = 0.
                loss = bed.relax(gravity[i],.66,angular=None if angular is None else angular[i],passes=passes)
                np.testing.assert_allclose(h[i],bed.h,atol=1.e-14,rtol=0.)
                np.testing.assert_allclose(escaped[i],loss,atol=1.e-14,rtol=0.)
                self.assertAlmostEqual(float(flows[i]/bed.capacity),bed.flow,places=12)
                self.assertAlmostEqual(float(h[i].sum()+escaped[i].sum()),float(before[i].sum()),places=12)

    def test_swept_flight_and_press(self):
        native = BareStation.draw(17876001).material()
        candidate = deepcopy(native)
        native.engine = 'native'
        self.assertEqual(candidate.engine,'mjlab')
        chute = np.array([.416,.265,1.190])
        for tick in range(0,4001,10):
            tilt = Rotation.from_euler('x',.02*np.sin(tick/400.)).as_matrix()
            for bed in (native,candidate):
                bed.integrate(tick,min(1.,tick/3500),chute+[.001,0.,-.003],tilt,chute)
            if tick%100==0:
                np.testing.assert_allclose(candidate.h,native.h,atol=1.e-12,rtol=0.)
                actual,expected = candidate.particles(),native.particles()
                assert actual is not None and expected is not None
                np.testing.assert_allclose(actual,expected,atol=1.e-12,rtol=0.)
        for _ in range(500):
            for bed in (native,candidate):
                bed.advance(50.*PATCH_AREA/AREA)
        np.testing.assert_allclose(candidate.depth,native.depth,atol=1.e-12,rtol=0.)
        np.testing.assert_allclose(candidate.surface(),native.surface(),atol=1.e-12,rtol=0.)
