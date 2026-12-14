"""Integration checks for the real recording and the exported MuJoCo replay."""
import unittest

import mujoco as mj
import numpy as np

from coforobo.world.retarget import SCENE, TRAJECTORY
from coforobo.world.track import ANCHORS, carry_frames


class CarryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(TRAJECTORY) as archive:
            cls.traj = dict(archive)

    def test_video_track(self):
        frames = self.traj["frame"]
        np.testing.assert_array_equal(frames, carry_frames())
        # Additional manually picked centres, not supplied to optical flow.
        check = np.array([[800, 260, 230], [923, 121, 282], [990, 56, 221],
                          [1080, 55, 210], [1200, 35, 169], [1290, 51, 154]])
        self.assertFalse(np.intersect1d(check[:, 0], ANCHORS[:, 0]).size)
        tracked = self.traj["uv"][check[:, 0] - frames[0]]
        error = np.linalg.norm(tracked - check[:, 1:], axis=1)
        print(f"Six extra labels: mean/max {error.mean():.2f}/{error.max():.2f} px")
        self.assertLess(error.max(), 8)

    def test_tool_clearance(self):
        model = mj.MjModel.from_xml_path(str(SCENE))
        data = mj.MjData(model)
        tool = np.flatnonzero(model.geom_bodyid == model.body("basket").id)
        proxies = []
        for name in ("grinder", "espresso"):
            ids = np.flatnonzero(model.geom_bodyid == model.body(name).id)
            self.assertTrue(np.any(model.geom_type[ids] == mj.mjtGeom.mjGEOM_MESH))
            colliders = ids[model.geom_contype[ids] != 0]
            self.assertTrue(len(colliders))
            proxies.extend(colliders)
        # The visual tool has contacts disabled. Query distances explicitly.
        minimum = .1
        for pose in self.traj["qpos"]:
            data.qpos[:] = pose
            mj.mj_forward(model, data)
            minimum = min(mj.mj_geomDistance(model, data, a, b, minimum, None)
                          for a in tool for b in proxies)
        print(f"Minimum clearance to equipment proxies: {minimum * 1000:.2f} mm")
        self.assertGreater(minimum, .001)

    def test_replay(self):
        model = mj.MjModel.from_xml_path(str(SCENE))
        data = mj.MjData(model)
        poses = self.traj["qpos"]
        self.assertEqual(poses.shape, (604, model.nq))
        self.assertLess(np.abs(np.diff(poses, axis=0)).max(), .06)
        limited = model.jnt_limited.astype(bool)
        joints = poses[:, model.jnt_qposadr[limited]]
        lo, hi = model.jnt_range[limited].T
        self.assertTrue(((joints >= lo) & (joints <= hi)).all())
        positions = []
        for pose in poses:
            data.qpos[:] = pose
            mj.mj_forward(model, data)
            positions.append(data.body("basket").xpos.copy())
            rot = data.body("basket").xmat.reshape(3, 3)
            self.assertGreater(np.trace(rot), 1 + 2 * np.cos(np.deg2rad(3)))
            # The standing robot has foot contacts. Only check the carrying arm.
            for contact in data.contact:
                bodies = model.geom_bodyid[contact.geom]
                for body in bodies:
                    name = model.body(body).name
                    self.assertFalse(name.startswith((
                        "left_shoulder", "left_elbow", "left_wrist", "left_hand")), name)
        np.testing.assert_allclose(positions, self.traj["basket_xyz"], atol=1e-8)
        err = np.linalg.norm(positions - self.traj["target_xyz"], axis=1)
        self.assertLess(err.max(), .002)
        self.assertGreater(np.linalg.norm(positions[-1] - positions[0]), .2)
        np.testing.assert_allclose(positions[-1], data.site("dose_target").xpos, atol=.002)
