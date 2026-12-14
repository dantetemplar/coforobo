"""Policy/integrity checks without launching training or reading held-out scores."""
import unittest

import numpy as np
import torch

from experiments.ppo.ppo import ACTIONS, Agent, INPUTS, LIMIT, Residual, gae, update
from experiments.common.proprio import Packet
from experiments.ppo.rollout import rewards
from experiments.ppo.train_full import TEST, VALIDATION, eval_cases, train_cases


def sensors():
    return Packet(np.zeros(45), np.zeros(45), np.zeros(45), np.array([[1., 0, 0, 0, 0, 0, 0, 0, 0, 9.81]]*2),
                  np.zeros((2, 33)))


class FullPPO(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(784)
        self.net = Agent()
        self.chunk = np.zeros((100, 45))
        self.code = np.arange(6, dtype=float)
        self.order = np.arange(45)

    def test_zero_initial_residual_and_proprioception_only(self):
        layer = Residual(self.net, self.order, deterministic=True)
        packet = sensors()
        actual = layer.adjust(packet, self.chunk, self.code)
        np.testing.assert_array_equal(actual, self.chunk)
        obs = layer.records[0][0]
        self.assertEqual(len(obs), INPUTS)
        self.assertTrue(np.all(obs[:442] == 0))
        packet.touch[1, 21] = 4.
        layer.adjust(packet, self.chunk, self.code)
        self.assertFalse(np.array_equal(obs, layer.records[1][0]))
        self.assertEqual(set(Packet.__annotations__), {'q', 'dq', 'tau', 'imu', 'touch'})

    def test_saturated_actions_remain_bounded_and_smooth(self):
        layer = Residual(self.net, self.order, deterministic=True)
        end = np.zeros(45)
        for sign in [1.]*12 + [-1.]*12:
            with torch.no_grad():
                self.net.actor[-1].bias.fill_(sign*100.)
            action = layer.adjust(sensors(), self.chunk, self.code)
            self.assertTrue((abs(action) <= LIMIT+1e-12).all())
            self.assertTrue((action[:, [5, 11]] == 0.).all())
            self.assertLess(abs(action[0]-end).max(), 1.e-6)
            end = action[-1]
        self.assertEqual(np.count_nonzero(end), ACTIONS)

    def test_gae_does_not_cross_reset(self):
        np.testing.assert_allclose(gae([1, 2, -3], [.2, .5, .8], gamma=1., lam=1.), [-.2, -1.5, -3.8])
        np.testing.assert_allclose(gae([-5], [.3]), [-5.3])

    def test_on_policy_update_and_stale_rejection(self):
        layer = Residual(self.net, self.order)
        for i in range(32):
            layer.adjust(sensors(), self.chunk, self.code)
        batch = layer.batch(np.linspace(-1, 1, 32))
        optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-4)
        before = self.net.actor[-1].weight.detach().clone()
        result = update(self.net, optimizer, [batch])
        self.assertEqual(result['transitions'], 32)
        self.assertTrue(np.isfinite(result['approx_kl']))
        self.assertFalse(torch.equal(before, self.net.actor[-1].weight))
        with self.assertRaises(AssertionError):
            update(self.net, optimizer, [batch])

    def test_net_force_penalty_and_short_terminal(self):
        n = 151
        log = dict(grip_n=np.ones((n, 3)), mat_n=np.zeros(n), basket_xyz=np.ones((n, 3))*1.18,
                   fork_n=np.ones(n), pad_n=np.zeros(n), travel=np.zeros(n), dose=np.zeros(n),
                   steady=np.zeros(n, bool))
        vectors = np.zeros((n, 2, 3))
        clean = rewards(log, vectors, 2, False)
        vectors[100:120, 0] = [9., 0., 10.]
        bad = rewards(log, vectors, 2, False)
        self.assertEqual(clean[0], bad[0])
        self.assertLess(bad[1], clean[1])
        self.assertLess(clean[-1], 0.)
        np.testing.assert_array_equal(rewards({}, [], 1, False), [-5.])

    def test_warp_terminal_failure_and_vector_penalty(self):
        from experiments.ppo.ppo_warp import score
        log = dict(grip_n=np.ones((10, 3)), basket_xyz=np.tile([.39, .03, 1.19], (10, 1)),
                   fork_n=np.ones(10), pad_n=np.zeros(10), travel=np.zeros(10), dose=np.zeros(10))
        control = score(log, 2, False)
        log['fork_n'][-1] = 12.5
        overload = score(log, 2, False)
        self.assertAlmostEqual(control[0], overload[0])
        self.assertLess(overload[1], control[1])
        with self.assertRaises(ValueError):
            score(log, 1, False)

    def test_monitor_requires_matched_scenes(self):
        from experiments.ppo.progress import compare
        case = dict(seed=123, suite='push', index=1, scene=[.38, .05, 44., 0., 0.],
                    push=[2000, -6., 7.], dual=False)
        candidate = dict(case, dual=True)
        self.assertEqual(compare([case], [candidate], 'dual')['wins'], 1)
        for changed in (dict(candidate, scene=None), dict(candidate, push=None), dict(candidate, seed=124)):
            with self.assertRaises(ValueError):
                compare([case], [changed], 'dual')

    def test_scene_holdout(self):
        train = {r for k in range(1, 33) for r in train_cases(k, 4)}
        validation, test = set(eval_cases(VALIDATION)), set(eval_cases(TEST))
        self.assertEqual(len(train), 128)
        self.assertTrue(train.isdisjoint(validation | test))
        self.assertTrue(test.isdisjoint(validation))
        self.assertEqual(sum(r[2] == 'push' for r in train), 64)
        for split in (train, validation, test):
            for seed, i, _ in split:
                for suite in ('push', 'stationary'):
                    self.assertIn((seed, i, suite), split)
        with self.assertRaises(ValueError):
            list(train_cases(1, 3))
