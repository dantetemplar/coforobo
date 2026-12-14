"""Independent portable holder, WBC registration and grip-gated rewards."""
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np
import torch
from mjlab.tasks.registry import load_env_cfg

from coforobo_wbc import HOLDER_XML, PICK_CLIP, PICK_TASK, PICK_XML
from coforobo_wbc.task import DoseCycle, load


class PickupWbcTest(unittest.TestCase):
    def test_registered_separate_holder(self):
        cfg = load_env_cfg(PICK_TASK)
        self.assertIn("holder", cfg.scene.entities)
        cmd = cfg.commands["motion"]
        self.assertNotIn("basket", cmd.body_names)
        self.assertIn("left_hand_mount", cmd.body_names)
        self.assertEqual(cmd.rsi.sampling_mode, "start")
        self.assertEqual(cmd.motion_file, str(PICK_CLIP))

    @unittest.skipUnless(PICK_CLIP.is_file(), "run make pickup first")
    def test_motion_orders_and_passive_payload(self):
        m = mj.MjModel.from_xml_path(str(PICK_XML))
        tool = mj.MjModel.from_xml_path(str(HOLDER_XML))
        self.assertEqual((tool.nq, tool.nv, tool.nu, tool.neq), (7, 6, 0, 0))
        self.assertEqual(tool.joint(0).type.item(), mj.mjtJoint.mjJNT_FREE)
        self.assertEqual((m.nq, m.nu), (52, 45))
        with np.load(PICK_CLIP) as clip:
            self.assertNotIn("basket", clip["body_names"])
            self.assertNotIn("portafilter", clip["joint_names"])
            self.assertEqual(clip["joint_pos"].shape[1], 45)
            np.testing.assert_array_equal(clip["joint_names"], [m.joint(j).name for j in m.actuator_trnid[:, 0]])
            np.testing.assert_allclose(clip["holder_pose"][0], tool.qpos0)
            picked = clip["phase"] == "insert"
            self.assertTrue((clip["holder_pose"][picked, 2] > tool.qpos0[2]+.11).all())
            self.assertTrue((clip["grip_n"][picked] > .5).all())
            self.assertFalse(clip["mat_n"][picked].any())

    def test_force_over_control_interval(self):
        history = torch.zeros(2, 1, 20, 3)
        history[0, 0, 1:, 2] = 4.
        contact = SimpleNamespace(data=SimpleNamespace(force_history=history, force=history[:, :, 0]))
        env = SimpleNamespace(scene={"fork_load": contact})
        torch.testing.assert_close(load(env, "fork_load"), torch.tensor([3.8, 0.]))

    def test_contact_and_press_without_pickup_do_not_count(self):
        def force():
            return SimpleNamespace(data=SimpleNamespace(force=torch.ones(2, 1, 3)))

        pose = torch.tensor([[[0., 0., .15]]] * 2)
        tool = SimpleNamespace(body_link_pos_w=pose, body_link_quat_w=torch.tensor([[[1., 0, 0, 0]]] * 2))
        station = SimpleNamespace(joint_pos=torch.full((2, 1), .006), site_pos_w=pose.clone(),
                                  geom_pos_w=torch.zeros(2, 1, 3))
        scene = {"robot": SimpleNamespace(body_names=["pelvis"]),
                 "holder": SimpleNamespace(body_names=["basket"], data=tool),
                 "station": SimpleNamespace(site_names=["dose_target"], geom_names=["mat"], data=station),
                 "mat_load": SimpleNamespace(data=SimpleNamespace(found=torch.zeros(2, 1))),
                 "fork_load": force(), "pad_load": force(), "thumb_load": force(),
                 "middle_load": force(), "index_load": force()}
        scene["thumb_load"].data.force[1] = 0
        env = SimpleNamespace(scene=scene, num_envs=2, device="cpu")
        reward = DoseCycle(None, env)
        for _ in range(5):
            reward(env)
        self.assertFalse(reward.fill.any())
        # Only the first world has an opposing grip during a free lift.
        scene["fork_load"].data.force.zero_()
        reward(env)
        scene["fork_load"].data.force.fill_(1.)
        scene["thumb_load"].data.force.fill_(1.)
        for _ in range(5):
            reward(env)
        self.assertTrue(reward.fill[0] > 0)
        self.assertEqual(reward.fill[1], 0)
        reward.reset(torch.tensor([0]))
        self.assertFalse(reward.picked.any())
