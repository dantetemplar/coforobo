"""Run after coffee-prepare. No GPU or training required."""
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np
import torch
from mjlab.tasks.registry import load_env_cfg

from coforobo_wbc import CLIP, FPS, ROBOT_XML, STATION_XML, TASK
from coforobo_wbc.task import DoseCycle


class Models(unittest.TestCase):
    def test_native_task_and_motion(self):
        cfg = load_env_cfg(TASK, play=True)
        self.assertAlmostEqual(cfg.decimation * cfg.sim.mujoco.timestep, 1 / FPS)
        model = mj.MjModel.from_xml_path(str(ROBOT_XML))
        data = mj.MjData(model)
        station = mj.MjModel.from_xml_path(str(STATION_XML))
        self.assertEqual((model.nq, model.nu, station.nu, station.nq), (52, 45, 0, 1))
        self.assertEqual(station.joint(0).name, "travel")
        with np.load(CLIP) as clip:
            self.assertEqual(clip["fps"].item(), FPS)
            self.assertEqual(clip["joint_pos"].shape[1], 45)
            self.assertNotIn("travel", clip["joint_names"])
            np.testing.assert_array_equal(clip["joint_names"], [model.joint(j).name for j in model.actuator_trnid[:, 0]])
            np.testing.assert_array_equal(clip["body_names"], [model.body(i).name for i in range(1, model.nbody)])
            for i in (0, clip["travel"].argmax(), -1):
                data.qpos[7:] = clip["joint_pos"][i]
                mj.mj_forward(model, data)
                np.testing.assert_allclose(data.xpos[1:], clip["body_pos_w"][i], atol=1e-6)


class Interlocks(unittest.TestCase):
    def setUp(self):
        # Two parallel worlds, with one channel held back as a negative control.
        self.robot = SimpleNamespace(body_link_pos_w=torch.zeros(2, 1, 3),
                                     body_link_quat_w=torch.tensor([[[1., 0, 0, 0]]] * 2))
        self.station = SimpleNamespace(joint_pos=torch.full((2, 1), .006),
                                       site_pos_w=torch.zeros(2, 1, 3),
                                       geom_pos_w=torch.tensor([[[0., -.265, -.147]]] * 2))
        self.fork = torch.ones(2, 1, 3)
        self.pad = torch.ones(2, 1, 3)
        scene = {
            "robot": SimpleNamespace(body_names=["basket"], data=self.robot),
            "station": SimpleNamespace(site_names=["dose_target"], geom_names=["mat"], data=self.station),
            "fork_load": SimpleNamespace(data=SimpleNamespace(force=self.fork)),
            "pad_load": SimpleNamespace(data=SimpleNamespace(force=self.pad)),
        }
        self.env = SimpleNamespace(scene=scene, device="cpu", num_envs=2)
        self.reward = DoseCycle(None, self.env)

    def run_steps(self, n):
        for _ in range(n):
            self.reward(self.env)

    def test_no_touch_or_short_tap(self):
        self.pad[1] = 0
        self.run_steps(3)
        self.assertFalse(self.reward.fill.any())
        self.run_steps(1)
        self.assertEqual(self.reward.fill.tolist(), [1, 0])
        self.fork[0] = 0
        self.run_steps(1)
        self.assertFalse(self.reward.fill.any())

    def test_hold_and_independent_reset(self):
        self.run_steps(4)
        self.pad.zero_()
        self.station.joint_pos.zero_()
        self.run_steps(self.reward.duration)
        self.assertFalse(self.reward.hold.any())
        self.reward.reset(torch.tensor([1]))
        self.fork.zero_()
        self.robot.body_link_pos_w[:, :, 1] = -.26
        self.run_steps(75)
        self.assertEqual(self.reward.hold.tolist(), [75, 0])
