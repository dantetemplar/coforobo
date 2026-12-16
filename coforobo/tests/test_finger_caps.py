"""Geometric invariants for the opt-in contact experiment."""
import unittest
from dataclasses import replace

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

from coforobo.env.bare import BareStation
from coforobo.env.cap_station import CapStation
from coforobo.scene.finger_caps import CUT, NORMALS, fit
from coforobo.scene.tool_geometry import pieces


class FingerCaps(unittest.TestCase):
    def test_containment_and_max_recession(self):
        for digit,normal in NORMALS.items():
            v = pieces(f'left_hand_{digit}_link')[3]
            cap = fit(digit,2.)
            planes = ConvexHull(v).equations
            self.assertLessEqual((cap.hull@planes[:,:3].T+planes[:,3]).max(),1e-12)
            self.assertGreater(len(cap.radii),0)
            self.assertTrue((cap.radii>0).all())
            self.assertLessEqual((cap.centers@planes[:,:3].T+planes[:,3]+cap.radii[:,None]).max(),1e-12)
            # Every original vertex projects back inside the retained convex core
            # within CUT. By convexity the same bound holds between vertices.
            axis = np.array(normal)/np.linalg.norm(normal)
            retreat = np.maximum(0,v@axis-(cap.hull@axis).max())
            self.assertLessEqual(retreat.max(),CUT+1e-12)
            core = ConvexHull(cap.hull).equations
            self.assertLessEqual(((v-retreat[:,None]*axis)@core[:,:3].T+core[:,3]).max(),1e-12)

    def test_compiled_capsules_inside_original(self):
        model,_ = replace(CapStation.draw(17875002),radius_mm=2.,capsules=True).build()
        original,_ = BareStation.draw(17875002).build()
        for key in ('body_mass','body_inertia','body_ipos','qpos0'):
            np.testing.assert_array_equal(getattr(model,key),getattr(original,key))
        link = 'left_hand_thumb_2_link'
        planes = ConvexHull(pieces(link)[3]).equations
        count = 0
        for i in range(model.ngeom):
            g = model.geom(i)
            if not g.name.startswith(f'shell_{link}_3_cap_'):
                continue
            self.assertEqual(g.type.item(),mj.mjtGeom.mjGEOM_CAPSULE)
            count += 1
            rotation = np.empty(9)
            mj.mju_quat2Mat(rotation,g.quat)
            for sign in (-1,1):
                point = g.pos+sign*g.size[1]*rotation.reshape(3,3)[:,2]
                self.assertLessEqual((planes[:,:3]@point+planes[:,3]+g.size[0]).max(),1e-12)
        self.assertGreater(count,0)

    def test_model_invariants(self):
        original,_ = BareStation.draw(17875002).build()
        candidate,_ = replace(CapStation.draw(17875002),radius_mm=2.,capsules=False,digits=tuple(NORMALS)).build()
        for key in ('body_mass','body_inertia','body_ipos','body_iquat','qpos0','dof_M0',
                    'dof_invweight0','actuator_gainprm','actuator_biasprm','actuator_ctrlrange'):
            np.testing.assert_array_equal(getattr(candidate,key),getattr(original,key),err_msg=key)
        for digit in NORMALS:
            link = 'left_hand_'+digit+'_link'
            name = 'shell_'+link+'_3'
            old = original.geom(name)
            for k in range(len(fit(digit,2.).radii)):
                g = candidate.geom(f'{name}_cap_{k}')
                self.assertEqual(g.type.item(),mj.mjtGeom.mjGEOM_SPHERE)
                self.assertEqual(g.bodyid.item(),candidate.body(link).id)
                self.assertEqual(g.rgba[3],0.)
                for key in ('contype','conaffinity','condim','priority','friction','solref','solimp','margin','gap'):
                    np.testing.assert_array_equal(getattr(g,key),getattr(old,key),err_msg=key)
        self.assertEqual(candidate.ngeom-original.ngeom,sum(len(fit(k,2.).radii) for k in NORMALS))
        # Building the candidate must not mutate the cached vertex data or default model.
        again,_ = BareStation.draw(17875002).build()
        np.testing.assert_array_equal(again.mesh_vert,original.mesh_vert)
        self.assertEqual(again.ngeom,original.ngeom)
