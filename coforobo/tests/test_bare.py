"""Regression tests for the free, heel-free H2 portafilter."""

from __future__ import annotations

import unittest
from dataclasses import asdict

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.audit.bare_score import supported
from coforobo.env.bare import BareCell, BareStation, check_model
from coforobo.env.press_cell import Station
from coforobo.policy.pickup_bc import park


class RimChecks(unittest.TestCase):
    def test_signed_gaps_and_rigid_transforms(self):
        from coforobo.scripts.tamper_clearance import clearance
        half = np.array([.00275,.004257,.00975])
        for rotation in (Rotation.identity(),Rotation.from_rotvec([.2,-.4,.15])):
            def pose(x,z):
                return np.r_[rotation.apply([x,0.,z])+[.4,.1,1.],rotation.as_quat(scalar_first=True)]
            box = pose(.03225,-.01125)
            above = clearance(pose(.0008,.005),box,.029,.006,half)
            self.assertFalse(above['overlap'])
            self.assertAlmostEqual(above['axial_um'],500.)
            for x,gap in [(.0002,300.),(.0008,-300.)]:
                result = clearance(pose(x,.003),box,.029,.006,half)
                self.assertAlmostEqual(result['radial_um'],gap)
                self.assertEqual(result['overlap'],gap<0.)

    def test_turn3_tilted_rim_graze(self):
        from coforobo.scripts.tamper_clearance import clearance
        # First rejected pre-integration pose in the guarded command replay.
        foot = np.array([.41557878255844116,.051115091890096664,1.0694599151611328,
                         .9389739036560059,-.0013936276081949472,-.0019253535429015756,.34398025274276733])
        rim = np.array([.4205317199230194,.08242931216955185,1.0536826848983765,
                        .7635676264762878,.00010788835788844153,.002285085152834654,.645723819732666])
        half = np.array([.00275,.004257,.00975])
        contact = clearance(foot,rim,.029,.006,half)
        self.assertTrue(contact['overlap'])
        self.assertAlmostEqual(contact['radial_um'],-7.26,delta=.1)
        foot[2] += .0001
        self.assertFalse(clearance(foot,rim,.029,.006,half)['overlap'])

    def test_probe_matches_cylinder_box_contact(self):
        from coforobo.scripts.tamper_clearance import rim_report
        m = mj.MjModel.from_xml_string('''<mujoco><worldbody>
          <body name="basket"><geom type="box" name="rim" pos=".03225 0 -.01125" size=".00275 .004257 .00975"/></body>
          <body name="tamper"><freejoint/><geom type="cylinder" name="tamper_base" pos="0 0 .006" size=".029 .006"/></body>
          </worldbody></mujoco>''')
        d = mj.MjData(m)
        for x in (.0002,.0008):
            d.qpos[:3] = [x,0.,-.003]
            mj.mj_forward(m,d)
            q = d.qpos.copy()
            report = rim_report(m,d)
            np.testing.assert_array_equal(q,d.qpos)
            self.assertAlmostEqual(report['offset_mm'],x*1000.)
            segment, = report['segments']
            self.assertEqual(segment['overlap'],bool(d.ncon))
            self.assertEqual(segment['overlap'],segment['native_um']<0)
            self.assertEqual(len(segment['contacts']),d.ncon)


class BareChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.domain = BareStation.draw(17823006)
        cls.model,cls.bed = cls.domain.build()

    def test_removed_not_hidden(self) -> None:
        m = self.model
        check_model(m)
        old,_ = Station.draw(self.domain.seed).build()
        self.assertEqual((m.ngeom,m.nmesh),(old.ngeom-1,old.nmesh-1))
        with self.assertRaises(ValueError):
            check_model(old)
        self.assertAlmostEqual(m.body('tamper').mass.item(),.294)
        for k in ('mass','ipos','inertia'):
            np.testing.assert_array_equal(getattr(old.body('basket'),k),getattr(m.body('basket'),k))
        self.assertEqual(sum(m.geom(i).name.startswith('sleeve_') for i in range(m.ngeom)),14)
        self.assertEqual(m.joint('portafilter').type.item(),mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(m.neq,0)

    def test_versioned_reset(self) -> None:
        self.assertEqual(self.domain,BareStation.from_record(asdict(self.domain)))
        with self.assertRaises(ValueError):
            BareStation.from_record(asdict(Station.draw(self.domain.seed)))
        q = self.model.qpos0
        np.testing.assert_allclose(q[53:55],self.domain.pose[:2])
        normal = Rotation.from_quat(q[[57,58,59,56]]).as_matrix()[2,2]
        self.assertAlmostEqual(np.degrees(np.arccos(normal)),9.21,places=2)

    def test_free_balance(self) -> None:
        initial = park(self.model)
        c = BareCell(self.domain,self.model,self.bed,initial)
        for _ in range(250):
            self.assertIsNone(c.step(initial))
        t = c.trace
        self.assertNotIn('heel_n',t)
        self.assertGreater(min(t['base_n'][-50:]),3.)
        self.assertGreater(min(t['handle_mat_n'][-50:]),.2)
        self.assertAlmostEqual(np.mean(t['mat_n'][-50:]),.38*9.81,delta=.01)
        self.assertFalse(np.any(t['grip_n']))
        self.assertFalse(c.picked)
        c.returned = True
        self.assertFalse(c.lost_grasp(True,True,c.level_z-c.floor_z))
        self.assertTrue(c.lost_grasp(False,True,c.level_z-c.floor_z))

    def test_supervisor_jacobian(self) -> None:
        from coforobo.control.arms import Arms
        from coforobo.teacher.bare_labels import Chain
        m = Arms().model
        d = mj.MjData(m)
        chain = Chain(m)
        q = np.random.default_rng(1285).uniform(chain.lo,chain.hi,(12,7))
        p,r,j = chain.fk(q)
        jac = np.empty((6,m.nv))
        h = d.body('left_hand_mount')
        for i,angles in enumerate(q):
            d.qpos[24:31] = angles
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            mj.mj_jacBody(m,d,jac[:3],jac[3:],h.id)
            jac[3:] *= .12
            np.testing.assert_allclose(p[i],h.xpos,atol=1.e-10)
            np.testing.assert_allclose(r[i],h.xmat.reshape(3,3),atol=1.e-10)
            np.testing.assert_allclose(j[i],jac[:,23:30].T,atol=1.e-10)

    def test_retarget_changes_only_training_wrist(self) -> None:
        from coforobo.control.arms import Arms
        from coforobo.teacher.bare_labels import Chain, adjust
        c = Chain(Arms().model)
        arm = np.tile([-.28,.14,-.83,-.05,1.29,.12,-.43],(2,1))
        q,mm,deg = adjust(c,arm,np.array([4400,6000]),9.18,14.,4.05)
        np.testing.assert_allclose(q[0],arm[0],atol=1.e-8)
        self.assertLess(mm.max(),.001)
        self.assertLess(deg.max(),.001)
        r = Rotation.from_matrix(c.fk(q)[1])
        relative = r[0].inv()*r[1]
        if not isinstance(relative, Rotation):
            raise TypeError('Invalid rotation')
        self.assertAlmostEqual(np.degrees(relative.magnitude()),9.18,places=3)

    def test_button_labels_preserve_normal(self) -> None:
        from coforobo.control.arms import Arms
        from coforobo.teacher.bare_labels import Chain, clearance
        m = Arms().model
        chain = Chain(m,'right')
        q = np.tile([-.75,-.3,1.,.3,1.05,.35,.1],(1,1820,1))
        goals = np.zeros((1,1820,45))
        goals[:,:,31:38] = q
        new,mm,ang = clearance(chain,goals,9.,5.)
        self.assertLess(mm.max(),.001)
        self.assertLess(ang.max(),.001)
        np.testing.assert_array_equal(new[:,:1330],q[:,:1330])
        np.testing.assert_array_equal(new[:,1801:],q[:,1801:])
        pos,_,_ = chain.fk(np.stack([q[0,1550],new[0,1550]]))
        direction = np.array([.919970561,.391987457,0.])
        self.assertAlmostEqual(float((pos[1]-pos[0]) @ direction),0.,places=6)
        with self.assertRaises(ValueError):
            clearance(chain,goals,15.,0.)

    def test_teacher_turn_filter_preserves_anchors(self) -> None:
        from coforobo.teacher.bare_landing import filter_turn
        q = np.zeros((201,67))
        q[100:,24] = .002
        q[100:,31] = .003
        filtered = filter_turn(q,32.)
        np.testing.assert_array_equal(filtered[[0,-1]],q[[0,-1]])
        np.testing.assert_array_equal(filtered[:,31:],q[:,31:])
        self.assertLess(abs(np.diff(filtered[:,24])).max(),.0001)

    def test_support_without_prop(self) -> None:
        base = np.array([3.,0.,3.,3.])
        handle = np.array([0.,3.,.1,0.])
        grip = np.ones((4,3))
        grip[-1,0] = 0.
        np.testing.assert_array_equal(supported(base,handle,grip),[True,False,False,False])
