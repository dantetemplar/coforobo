"""Robot layer checks: drive table, MjSpec application and shared metadata."""
import unittest
from pathlib import Path

import mujoco as mj
import numpy as np
from coforobo_h2 import assembly, drives, model, params, proprio, resources, stereo

ROOT = Path(__file__).resolve().parents[2]
WBC_XML = ROOT / 'out' / 'wbc_pickup_h2.xml'

SYNTHETIC = """
<mujoco>
  <worldbody>
    <body name="pelvis">
      <joint name="left_hip_pitch_joint" type="hinge"/>
      <joint name="left_hand_thumb_0_joint" type="hinge"/>
      <geom type="sphere" size=".05"/>
    </body>
  </worldbody>
  <actuator>
    <position name="left_hip_pitch_joint" joint="left_hip_pitch_joint" kp="1500" dampratio="1"/>
    <position name="left_hand_thumb_0_joint" joint="left_hand_thumb_0_joint" kp="500" dampratio="1"/>
  </actuator>
</mujoco>
"""


class Drives(unittest.TestCase):
    def test_table_values_and_provenance(self):
        for name, kp, kd, effort in (
                ('left_hip_pitch_joint', 200., 4., 360.),
                ('left_ankle_pitch_joint', 40., 2., 66.),
                ('waist_pitch_joint', 150., 3., 120.),
                ('left_shoulder_pitch_joint', 40., 2., 54.),
                ('left_wrist_yaw_joint', 20., 1., 25.),
                ('head_pitch_joint', 30., 1., 50.)):
            p = drives.params(name)
            self.assertIsNotNone(p)
            assert p is not None
            self.assertEqual((p['kp'], p['kd'], p['effort']), (kp, kd, effort))
            self.assertEqual(p['source'], 'unitree_rl_lab isaaclab3.0 UNITREE_H2_CFG')
        self.assertIsNone(drives.params('left_hand_thumb_0_joint'))

    def test_apply_spec_matches_compiled_model(self):
        spec = mj.MjSpec.from_string(SYNTHETIC)
        changed = drives.apply_spec(spec)
        self.assertEqual(set(changed), {'left_hip_pitch_joint'})
        m = spec.compile()
        hip = m.actuator('left_hip_pitch_joint').id
        hand = m.actuator('left_hand_thumb_0_joint').id
        self.assertAlmostEqual(float(m.actuator_gainprm[hip, 0]), 200.)
        self.assertAlmostEqual(float(-m.actuator_biasprm[hip, 2]), 4.)
        np.testing.assert_allclose(m.actuator_forcerange[hip], [-360., 360.])
        self.assertAlmostEqual(float(m.dof_armature[m.jnt_dofadr[m.actuator_trnid[hip, 0]]]), .01)
        # Dex3 hand actuator stays untouched.
        self.assertAlmostEqual(float(m.actuator_gainprm[hand, 0]), 500.)

    def test_apply_compiled_model(self):
        spec = mj.MjSpec.from_string(SYNTHETIC)
        m = spec.compile()
        changed = drives.apply(m)
        self.assertIn('left_hip_pitch_joint', changed)
        self.assertNotIn('left_hand_thumb_0_joint', changed)
        hip = m.actuator('left_hip_pitch_joint').id
        self.assertAlmostEqual(float(-m.actuator_biasprm[hip, 2]), 4.)

    @unittest.skipUnless(WBC_XML.exists(), 'run make pickup first')
    def test_full_h2_model_uses_official_drives(self):
        m = model.load(WBC_XML)
        names = [m.joint(j).name for j in m.actuator_trnid[:, 0]]
        self.assertEqual(len(names), 45)
        for name in names:
            a = m.actuator(name).id
            p = drives.params(name)
            if p is None:
                self.assertEqual(name.split('_')[0] in ('left', 'right'), True)
                self.assertIn('_hand_', name)
                continue
            self.assertAlmostEqual(float(m.actuator_gainprm[a, 0]), p['kp'])
            self.assertAlmostEqual(float(-m.actuator_biasprm[a, 2]), p['kd'])
            j = m.actuator_trnid[a, 0]
            self.assertAlmostEqual(float(m.dof_armature[m.jnt_dofadr[j]]), p['armature'])
        stiffness, damping = model.pd_gains(WBC_XML)
        self.assertAlmostEqual(stiffness['left_hip_pitch_joint'], 200.)
        self.assertAlmostEqual(damping['left_hip_pitch_joint'], 4.)
        self.assertAlmostEqual(stiffness['left_hand_thumb_0_joint'],
                               float(m.actuator_gainprm[m.actuator('left_hand_thumb_0_joint').id, 0]))


class Assembly(unittest.TestCase):
    def test_bundled_assets_present(self):
        self.assertTrue(resources.H2_MJCF.is_file())
        self.assertTrue(resources.H2_URDF.is_file())
        self.assertTrue(resources.G1_DONOR_XML.is_file())
        for side in params.HAND_SIDES:
            for digit in ('index_0', 'index_1', 'middle_0', 'middle_1', 'palm',
                          'thumb_0', 'thumb_1', 'thumb_2'):
                name = f'{side}_hand_{digit}_link.STL'
                self.assertTrue((resources.G1_HAND_ASSETS / name).is_file(), name)

    def test_bundled_tree_has_cameras_and_dex3_hands(self):
        root = assembly.h2_model().getroot()
        cameras = [c.attrib for c in root.iter('camera')]
        self.assertEqual([c['name'] for c in cameras], list(params.CAMERA_NAMES))
        for camera in cameras:
            self.assertEqual(camera['resolution'],
                             f'{params.CAMERA_COLS} {params.CAMERA_ROWS}')
            self.assertEqual(camera['mode'], 'fixed')
        mounts = [b.get('name') for b in root.iter('body')
                  if b.get('name', '').endswith('_hand_mount')]
        self.assertEqual(mounts, [f'{s}_hand_mount' for s in params.HAND_SIDES])
        hand_meshes = [m.get('file') for m in root.findall('asset/mesh')
                       if '_hand_' in (m.get('file') or '')]
        self.assertEqual(len(hand_meshes), 16)
        actuator = root.find('actuator')
        option = root.find('option')
        assert actuator is not None and option is not None
        self.assertEqual(len(actuator), 45)
        self.assertEqual(option.get('integrator'), 'implicitfast')

    def test_assembly_writes_official_body_gains(self):
        root = assembly.h2_model().getroot()
        for joint, kp, kd in (('left_hip_pitch_joint', '200.0', '4.0'),
                              ('waist_pitch_joint', '150.0', '3.0'),
                              ('left_shoulder_pitch_joint', '40.0', '2.0')):
            actuator = root.find(f"actuator/position[@joint='{joint}']")
            assert actuator is not None
            self.assertEqual(actuator.get('kp'), kp)
            self.assertEqual(actuator.get('kv'), kd)

    def test_bundled_model_loads_with_drives(self):
        m = model.load()
        self.assertEqual((m.nq, m.nu, m.ncam), (52, 45, 2))
        for name in ('head_left', 'head_right'):
            self.assertEqual(m.camera(name).name, name)
        hip = m.actuator('left_hip_pitch_joint').id
        self.assertAlmostEqual(float(m.actuator_gainprm[hip, 0]), 200.)
        self.assertAlmostEqual(float(-m.actuator_biasprm[hip, 2]), 4.)
        hand = m.actuator('left_hand_thumb_0_joint').id
        self.assertAlmostEqual(float(m.actuator_gainprm[hand, 0]), 500.)


class Stereo(unittest.TestCase):
    def test_pinhole_round_trip(self):
        origin = np.array([0., -1., 1.2])
        # Columns are right, down, forward (as in stereo.capture).
        rotation = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
        point = np.array([[0., 0., 1.0]])
        uv = stereo.project(point, origin, rotation)
        back = stereo.on_plane(uv, origin, rotation, point[0, 2])
        np.testing.assert_allclose(back, point, atol=1e-9)
        with self.assertRaisesRegex(ValueError, 'worktop'):
            sky = np.array([stereo.PRINCIPAL[0], stereo.PRINCIPAL[1] - 300.])
            stereo.on_plane(sky, origin, rotation, point[0, 2])

    def test_stereo_constants(self):
        self.assertEqual(stereo.EYES, ('head_left', 'head_right'))
        self.assertEqual((stereo.ROWS, stereo.COLS), (448, 544))
        np.testing.assert_allclose(stereo.PRINCIPAL, [(544 - 1) / 2, (448 - 1) / 2])


class Proprio(unittest.TestCase):
    def test_joint_order_is_31_body_plus_14_hands(self):
        self.assertEqual(len(proprio.BODY), 31)
        self.assertEqual(len(proprio.HANDS), 14)
        self.assertEqual(len(proprio.JOINTS), 45)
        self.assertEqual(proprio.JOINTS[0], 'left_hip_pitch_joint')
        self.assertEqual(proprio.HANDS[0], 'left_hand_thumb_0_joint')
        self.assertEqual(proprio.JOINTS.index('right_hand_middle_1_joint'), 44)
        m = model.load()
        np.testing.assert_array_equal(proprio.actuator_map(m), np.arange(45))

    def test_instrument_attaches_sensors_and_bus_reads(self):
        spec = model.spec()
        proprio.instrument(spec)
        m = spec.compile()
        names = {m.sensor(i).name for i in range(m.nsensor)}
        self.assertIn('h2_q_left_hip_pitch_joint', names)
        self.assertIn('h2_imu_acc', names)
        self.assertIn('h2_secondary_imu_quat', names)
        self.assertEqual(proprio.imu_offsets().shape, (2, 3))
        bus = proprio.SensorBus(m)
        data = mj.MjData(m)
        mj.mj_forward(m, data)
        packet = bus.read(data.sensordata)
        self.assertEqual(packet.q.shape, (45,))
        self.assertEqual(packet.imu.shape, (2, 10))
        self.assertEqual(packet.touch.shape, (2, 33))
        bus.latch(data.sensordata, np.zeros((2, 33)))


class Params(unittest.TestCase):
    def test_shared_metadata(self):
        self.assertEqual(params.ANCHOR_BODY, 'torso_link')
        self.assertEqual(params.FOOT_BODY_NAMES,
                         ('left_ankle_pitch_link', 'right_ankle_pitch_link'))
        self.assertAlmostEqual(params.FOOT_SOLE_Z, .058)
        self.assertAlmostEqual(params.PELVIS_Z, 1.04252)


if __name__ == '__main__':
    unittest.main()
