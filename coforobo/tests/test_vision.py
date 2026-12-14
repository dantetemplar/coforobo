"""Perception, demonstration split, and physically simulated recovery checks."""
import os
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from coforobo.perception.h2_stream import rectify
from coforobo.perception.head_camera import COLS, EYES, FOCAL, PRINCIPAL, ROWS, StereoPair, capture, estimate
from coforobo.world.pickup import SCENE
from coforobo.world.pickup_bc import WEIGHTS, PickupPolicy, park, place, poses
from coforobo.world.robot import ROBOT
from coforobo.world.visual_pickup import execute


class DetectorTests(unittest.TestCase):
    def test_bad_inputs_are_rejected(self):
        rgb = np.zeros((2, ROWS, COLS, 3), dtype=np.uint8)
        positions = np.array([[0, .03, 1.6], [0, -.03, 1.6]])
        axes = np.stack((np.eye(3), np.eye(3)))
        for pixels in (rgb, rgb[0]):
            with self.assertRaises(ValueError):
                estimate(StereoPair(pixels, positions, axes))

    @unittest.skipUnless(ROBOT == "h2" and SCENE.exists() and os.environ.get("MUJOCO_GL") == "egl",
                         "run make vision-check for head stereo")
    def test_physical_head_mount_both_views_and_sbs_input(self):
        m = mj.MjModel.from_xml_path(str(SCENE))
        truth = np.array([.38, .055, 44.])
        place(m, truth)
        d = mj.MjData(m)
        d.qpos[:] = park(m)
        mj.mj_forward(m, d)
        old = d.cam_xpos.copy()
        d.joint("head_pitch_joint").qpos[:] = .82
        mj.mj_forward(m, d)
        for eye in EYES:
            self.assertEqual(m.camera(eye).bodyid.item(), m.body("head_yaw_link").id)
        with mj.Renderer(m, height=ROWS, width=COLS) as renderer:
            with patch.object(renderer, "enable_depth_rendering", side_effect=AssertionError("depth leak")):
                pair = capture(renderer, d)
        self.assertAlmostEqual(np.linalg.norm(pair.origins[0] - pair.origins[1]), .06)
        self.assertGreater(np.linalg.norm(pair.origins - old), .05)
        for bad in (pair.rgb[::-1], np.stack([pair.rgb[0]]*2),
                    np.stack([pair.rgb[0], np.zeros_like(pair.rgb[1])])):
            with self.assertRaises(ValueError):
                estimate(StereoPair(bad, pair.origins, pair.rotations))
        # Loop the rendered pair through the same calibrated SBS adapter as TeleImager.
        mount = dict(parent_link="head_yaw_link", usable=True)
        world = np.eye(4)
        world[:3, :3] = d.body("head_yaw_link").xmat.reshape(3, 3)
        world[:3, 3] = d.body("head_yaw_link").xpos
        for i, key in enumerate(("T_link_cam", "T_link_cam_right")):
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = pair.rotations[i], pair.origins[i]
            mount[key] = (np.linalg.inv(world) @ transform).tolist()
        intrinsics = dict(usable=True, camera_model="Pinhole", image_size=[ROWS, COLS],
                          intrinsic=dict(fx=FOCAL, fy=FOCAL, cx=PRINCIPAL[0], cy=PRINCIPAL[1],
                                         k1=0, k2=0, k3=0, p1=0, p2=0))
        calibration = dict(handeye=dict(head=mount), intrinsics=dict.fromkeys(EYES, intrinsics))
        restored = rectify(np.hstack(pair.rgb), calibration, world)
        np.testing.assert_allclose(estimate(restored), estimate(pair), atol=1e-6)
        with self.assertRaises(ValueError):
            rectify(pair.rgb[0], calibration, world)


@unittest.skipUnless(ROBOT == "h2" and WEIGHTS.exists(), "run make vision-train first")
class PickupPolicyTests(unittest.TestCase):
    def test_split_and_limits(self):
        with np.load(WEIGHTS) as dataset:
            test = np.vstack((poses(24, 103), poses(8, 103)))
            for sample in test:
                self.assertFalse(np.any(np.all(np.isclose(dataset["attempted"], sample), axis=1)))
        policy = PickupPolicy()
        self.assertEqual(policy(test[0]).shape, (26, 7))
        for pose in ([.4, .05, 45], [.38, .05, -120], [np.nan, 0, 0]):
            with self.assertRaises(ValueError):
                policy(pose)

    def test_arm_plan_ignores_hidden_holder_state(self):
        from coforobo.world.pickup_motion import pickup_plan
        model = mj.MjModel.from_xml_path(str(SCENE))
        targets = PickupPolicy()([.38, .05, 45])
        ids = model.jnt_qposadr[model.actuator_trnid[:, 0]]
        plans = []
        with patch("coforobo.world.pickup_motion.expert_approach", side_effect=AssertionError("expert used")):
            for scene in poses(2, 67):
                place(model, scene)
                paths = pickup_plan(model, targets, lift_only=True)
                plans.append([park(model)[ids], *(p(.6)[ids] for p in paths.values())])
        np.testing.assert_array_equal(plans[0], plans[1])

    @unittest.skipUnless(os.environ.get("MUJOCO_GL") == "egl", "use make vision-check for stereo")
    def test_reobserve_without_reset(self):
        m = mj.MjModel.from_xml_path(str(SCENE))
        truth = np.array([.379, .055, 44.])
        place(m, truth)
        times = []
        with mj.Renderer(m, height=ROWS, width=COLS) as renderer:
            def observe(data):
                times.append(data.time)
                self.assertGreater(data.joint("head_pitch_joint").qpos.item(), .78)
                return estimate(capture(renderer, data))

            with patch("coforobo.world.pickup_motion.ik", side_effect=AssertionError("IK planner used")):
                cycle, estimates = execute(m, PickupPolicy(), observe, lift_only=True, block_first=True)
        self.assertEqual(len(times), 2)
        self.assertGreater(times[1], times[0] + 1.)
        self.assertLess(np.linalg.norm(estimates[0, :2] - truth[:2]), .0003)
        self.assertLess(abs(estimates[0, 2] - truth[2]), .25)
        log = cycle.trace
        end = log["phase"].index("retry_park")
        self.assertLess(np.ptp(np.array(log["basket_xyz"])[:end, 2]), .001)
        self.assertGreater(log["basket_xyz"][-1][2] - cycle.floor_z, .11)
        self.assertGreater(min(log["grip_n"][-1]), .5)
        self.assertEqual(log["mat_n"][-1], 0.)
