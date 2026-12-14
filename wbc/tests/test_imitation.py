"""Lightweight BC and dataset checks, including validation of saved rollouts."""
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
import torch
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg

from coforobo_wbc import OUT, FPS, TASK
from coforobo_wbc.clone import ArmNet, Clone, CHECKPOINT
from coforobo_wbc.library import directory, offset


class Cloning(unittest.TestCase):
    def test_offset(self):
        self.assertEqual(offset("dk1_07_x+06_y-06"), (.006, -.006))
        self.assertEqual(offset("grind"), (0., 0.))
        with self.assertRaises(ValueError):
            offset("unknown")

    def test_no_error_no_correction(self):
        x = torch.randn(4, 14)
        x[:, 8:] = 0.
        torch.testing.assert_close(ArmNet()(x), torch.zeros(4, 7))

    @unittest.skipUnless(directory("test").exists(), "run make library")
    def test_recordings_never_cross_splits(self):
        sets = []
        for split in ("train", "test"):
            ids = set()
            for path in directory(split).glob("*.npz"):
                ids.add(int(path.stem.split("_")[1]))
                with np.load(path) as clip:
                    basket = clip["body_names"].tolist().index("basket")
                    press = clip["travel"].argmax()
                    self.assertGreater(clip["travel"][press], .004)
                    xy = clip["body_pos_w"][press, basket, :2]
                    np.testing.assert_allclose(xy, [.416, .265] + np.array(offset(path.stem)), atol=.002)
            self.assertTrue(ids)
            sets.append(ids)
        self.assertTrue(sets[0].isdisjoint(sets[1]))

    @unittest.skipUnless(CHECKPOINT.exists(), "run make clone")
    def test_no_jacobian_at_inference(self):
        cfg = load_env_cfg(TASK, play=True)
        model = Scene(cfg.scene, device="cpu").compile()
        path = next(directory("test").glob("dk1_*.npz"))
        with np.load(path) as clip:
            controller = Clone(model, dict(clip))
            frame = clip["travel"].argmax()
            q = model.qpos0.copy()
            q[7:-1] = clip["joint_pos"][frame]
            q[0] += .003
        with patch.object(mj, "mj_jacBody", side_effect=AssertionError("expert was called")):
            targets = controller.targets(q, frame)
        self.assertEqual(targets.shape, (45,))
        self.assertTrue(np.all(np.isfinite(targets)))

    def test_saved_cycles(self):
        paths = sorted(directory("test").glob("dk1_*.npz"))
        if not paths or not all((OUT / f"bc_{p.name}").exists() for p in paths):
            self.skipTest("run make clone-check")
        for path in paths:
            with self.subTest(path=path.name), np.load(OUT / f"bc_{path.name}") as log:
                self.assertEqual(str(log["controller"]), "bc")
                np.testing.assert_allclose(log["grinder_xy"], offset(path.stem))
                self.assertEqual(log["dose"][-1], 1.)
                at = np.argmax(log["travel"])
                self.assertGreater(log["pad_n"][at], .2)
                self.assertGreater(log["fork_n"][at], .25)
                self.assertLess(log["travel"][-1], .0005)
                held = log["basket_xyz"][-round(1.5 * FPS):]
                self.assertLess(np.ptp(held, axis=0).max(), .006)
                np.testing.assert_allclose(held[-1, :2], [.39, 0], atol=.02)
