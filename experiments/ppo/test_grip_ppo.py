"""Checks for short, isolated wrist PPO. No training or final evaluation data required."""
from dataclasses import replace
import inspect
import unittest

import numpy as np
import torch

from experiments.grip.grip_env import (ALPHA, BEGIN, END, JOINTS, LIMIT, PERIOD, TRAIN, VALID, TEST,
                       GripEnv, command_block, observation, reward, sample)
from experiments.grip.grip_ppo import GripNet, episode, verdict
from experiments.ppo.ppo import update


class WristPPO(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.env = GripEnv()
        cls.case = sample(851225, 0, TRAIN, nominal=True)

    def test_isolated_actor_boundary(self):
        self.assertEqual(list(inspect.signature(observation).parameters),
                         ['target', 'q', 'dq', 'tau', 'touch', 'previous'])
        obs = self.env.reset(self.case)
        self.assertEqual(obs.shape, (93,))
        touch = np.linspace(.01, 2., 33)
        self.env.pressure = touch
        sensed = self.env.observe()
        np.testing.assert_allclose(sensed[50:83], np.sqrt(touch/5.))
        np.testing.assert_array_equal(sensed[:50], obs[:50])
        # Changing a hidden variable without changing measurements cannot affect the actor input.
        self.env.d.qpos[53:55] += .005
        np.testing.assert_array_equal(self.env.observe(), sensed)

    def test_randomization_only_at_reset_and_does_not_accumulate(self):
        env = self.env
        env.reset(self.case)
        before = env.d.qpos.copy()
        inertia = env.tool.inertia.copy()
        variant = replace(self.case, grams=425., com_mm=(3., -2.), friction=.94,
                          xy_mm=(1., -1.), yaw_deg=1.)
        env.reset(variant)
        np.testing.assert_array_equal(env.d.qpos[:53], before[:53])
        np.testing.assert_allclose(env.d.qpos[53:55]-before[53:55], [.001, -.001])
        np.testing.assert_allclose(env.tool.inertia, inertia*425/380)
        np.testing.assert_allclose(env.tool.ipos-env.com, [.003, -.002, 0.])
        self.assertAlmostEqual(env.m.geom_friction[env.handle, 0], .94)
        self.assertEqual(env.m.neq, 0)
        env.reset(self.case)
        np.testing.assert_array_equal(env.d.qpos, before)
        np.testing.assert_allclose(env.tool.inertia, inertia)
        self.assertEqual(env.m.geom_friction[env.handle, 0], 1.8)

    def test_bounds_and_zero_policy(self):
        x = self.env.reset(self.case)
        model = GripNet()
        zero = model.actor(torch.tensor(x)).detach().numpy()
        np.testing.assert_array_equal(zero, np.zeros(10))
        block = self.env.track.ctrl[:PERIOD, JOINTS]
        actuators, _ = command_block(block, np.zeros(10), zero)
        np.testing.assert_array_equal(actuators, block)
        u, last = command_block(block, np.zeros(10), np.full(10, 500.))
        self.assertTrue((abs(u-block) < LIMIT).all())
        np.testing.assert_allclose(u[-1]-block[-1], ALPHA*LIMIT)
        np.testing.assert_allclose(last, ALPHA)

    def test_reward_does_not_specify_a_grasp(self):
        self.assertEqual(list(inspect.signature(reward).parameters),
                         ['height', 'tilt', 'airborne', 'pressure', 'slip', 'failed'])
        good = np.tile([.12, .5, 1., 25., .3], (PERIOD, 1))
        for column, value in [(0, .05), (1, 10.), (2, 0.), (3, 60.), (4, 4.)]:
            bad = good.copy()
            bad[:, column] = value
            self.assertLess(reward(*bad.T, False), reward(*good.T, False))
        self.assertLess(reward(*good.T, True), reward(*good.T, False))
        self.assertFalse(verdict(good, None)['success'])
        complete = np.tile(good[0], (END-BEGIN, 1))
        self.assertTrue(verdict(complete, None)['success'])
        for k, v in ((0, .11), (1, 3.1), (2, 0.), (4, 3.01)):
            bad = complete.copy()
            bad[-100, k] = v
            self.assertFalse(verdict(bad, None)['success'])

    def test_training_split_and_paired_impulse(self):
        self.assertEqual(len(set(TRAIN+VALID+TEST)), len(TRAIN+VALID+TEST))
        for k in range(12):
            trial = sample(12158, k, TRAIN, push=True)
            static = sample(12158, k, TRAIN, push=False)
            # The zero-force case does not consume a magnitude draw. Its unused
            # impulse timestamps do not affect the shared physical reset.
            self.assertEqual(static.force_n, (0., 0., 0.))
            self.assertEqual(replace(trial, force_n=static.force_n, impulse_ms=static.impulse_ms,
                                     duration_ms=static.duration_ms), static)
            self.assertEqual(trial, sample(12158, k, TRAIN, push=True))
            self.assertLess(trial.impulse_ms+trial.duration_ms, END-BEGIN-300)

    def test_on_policy_real_contacts(self):
        torch.manual_seed(5411)
        net = GripNet()
        row, batch = episode(self.env, net, self.case, train=True)
        self.assertGreater(row['decisions'], 5)
        self.assertTrue(np.isfinite(batch['obs']).all())
        self.assertGreater(batch['obs'][:, 50:83].max(), .1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-4)
        stats = update(net, opt, [batch])
        self.assertEqual(stats['transitions'], row['decisions'])
        self.assertGreater(net.actor[-1].weight.abs().max().item(), 0.)
