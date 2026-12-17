"""CPU kinematics only; no simulation fallback or saved episodes required."""

import unittest

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coforobo.env.bare import BareStation
from coforobo.expert.v5 import indices
from experiments.probes.cycle_field import Field, Pickup
from experiments.probes.cycle_retarget import Retarget


class RetargetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m, _ = BareStation.draw(17980019).build()
        cls.anchor = cls.m.qpos0[-14:-7].copy()
        cls.ids = indices(cls.m)

    def setUp(self):
        self.net = Field().eval()
        self.policy = Retarget(self.net, self.ids, self.m, self.anchor)
        self.x = torch.zeros(1, 317)
        self.x[:, 201:208] = torch.tensor(self.anchor)
        self.x[:, 156 + 17 : 156 + 24] = torch.tensor(self.policy.data.qpos[self.policy.pos])

    @torch.no_grad()
    def test_identity(self):
        base = Pickup(self.net, self.ids)
        for _ in range(10):
            snapshot = self.x.clone()
            expected, _ = base(self.x)
            actual, _ = self.policy(self.x)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=0.0)
            torch.testing.assert_close(snapshot, self.x)
            self.x[:, 156:201][:, self.ids] += expected[:, :28] * 0.1

    @torch.no_grad()
    def test_wrist_transform(self):
        p = self.policy
        pose = self.anchor.copy()
        pose[:2] += [-0.02, 0.012]
        yaw = Rotation.from_euler("z", 6, degrees=True).as_matrix()
        target = yaw @ Rotation.from_quat(pose[[4, 5, 6, 3]]).as_matrix()
        pose[[4, 5, 6, 3]] = Rotation.from_matrix(target).as_quat()
        self.x[:, 201:208] = torch.tensor(pose)
        p(self.x)
        np.testing.assert_allclose(p.wrist(p.home), 0.0, atol=1e-8)
        q = np.array([-0.34, 0.04, -0.90, 0.59, 1.245, 0.04, 0.126])
        p.data.qpos[p.pos] = q
        mj.mj_kinematics(self.m, p.data)
        expected = pose[:3] + yaw @ (p.data.xpos[p.body] - self.anchor[:3])
        orientation = yaw @ p.data.xmat[p.body].reshape(3, 3)
        delta = p.wrist(q)
        carry = Retarget(self.net, self.ids, self.m, self.anchor, recenter=True)
        carry(self.x)
        np.testing.assert_allclose(carry.wrist(q), delta, atol=1e-6)
        self.x[:, 203] += 0.12
        carry(self.x)
        np.testing.assert_allclose(carry.wrist(q), 0.0, atol=1e-6)
        p.data.qpos[p.pos] = q + delta
        mj.mj_kinematics(self.m, p.data)
        np.testing.assert_allclose(p.data.xpos[p.body], expected, atol=1e-6)
        np.testing.assert_allclose(p.data.xmat[p.body].reshape(3, 3), orientation, atol=1e-6)
