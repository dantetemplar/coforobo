"""Joint PPO interface, causal history, hold semantics and physical credit assignment."""
from collections import deque
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from experiments.transformer.attn_net import HIDDEN, KNOTS, LAGS
from experiments.ppo.joint_policy import CAP, INPUTS, JointActor, JointNet, SIZE, UPPER, batch, blend, inputs
from experiments.ppo.ppo import gae, update
from experiments.common.proprio import Packet
from experiments.ppo.train_joint import joint_rewards


def packet():
    return Packet(np.zeros(45), np.zeros(45), np.zeros(45),
                  np.tile([1., 0., 0., 0., 0., 0., 0., 0., 0., 9.81], (2, 1)), np.zeros((2, 33)))


def dummy():
    actor = JointActor.__new__(JointActor)
    actor.agent = JointNet()
    actor.explore = False
    actor.previous = np.zeros(SIZE)
    actor.samples, actor.offsets, actor.records = [], [], []
    actor.start = np.zeros(45)
    actor.last = actor.start.copy()
    actor.history = deque(maxlen=max(LAGS)+1)
    actor.touch = deque(maxlen=40)
    actor.increment = np.zeros(45)
    actor.code = np.zeros(6, np.float32)
    actor.offset, actor.join = 0, True
    actor.deltas = deque()
    actor.last_basis = None
    actor.sight = SimpleNamespace(read=lambda rgb, q: (np.zeros(6), 0., 0., 0.))
    actor.net = lambda x: (torch.zeros(1, HIDDEN), torch.tensor([-1.]))
    actor.weight = torch.zeros(HIDDEN, 44*KNOTS*45)
    actor.bias = torch.zeros(44*KNOTS*45)
    return actor


class JointPPO(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(932)
        torch.set_num_threads(1)

    def test_zero_policy_and_limits(self):
        prior = np.zeros((100, 45))
        q = packet()
        x = inputs(q, np.arange(45), np.zeros(HIDDEN), np.zeros(6), prior, np.zeros(SIZE))
        self.assertEqual(len(x), INPUTS)
        self.assertEqual(SIZE, 28)
        initial = JointNet().actor(torch.from_numpy(x)).detach().numpy()
        np.testing.assert_array_equal(blend(prior, np.zeros(SIZE), initial)[0], prior)
        prev = np.zeros(SIZE)
        for value in [100.]*20 + [-100.]*20:
            y, prev = blend(prior, prev, np.full(SIZE, value))
            np.testing.assert_array_equal(y[:, :17], prior[:, :17])
            self.assertTrue((abs(y[:, UPPER]) <= CAP+1.e-10).all())
            np.testing.assert_allclose(y[-1, UPPER], prev*CAP)
        q.touch[1, 23] = 2.
        changed = inputs(q, np.arange(45), np.zeros(HIDDEN), np.zeros(6), prior, prev)
        self.assertNotEqual(changed[155+33+23], x[155+33+23])

    def test_corrected_history_and_no_double_application_at_replan(self):
        actor = dummy()
        with torch.no_grad():
            actor.agent.actor[-1].bias.fill_(.7)
        last = actor.last.copy()
        for _ in range(8):
            chunk, _, _ = actor.act_packet(None, packet(), np.arange(45))
            np.testing.assert_allclose(actor.history[-1][221:266], last, atol=1e-8)
            np.testing.assert_allclose(chunk[-1, UPPER], CAP*actor.previous, atol=1e-9)
            self.assertLess(float(abs(chunk[0]-last).max()), 1e-6)
            last = chunk[-1].copy()
        actor.net = lambda x: (torch.zeros(1, HIDDEN), torch.tensor([1.]))
        window, _, _ = actor.act_packet(None, packet(), np.arange(45))
        np.testing.assert_array_equal(window, np.tile(last, (100, 1)))
        self.assertEqual(len(actor.samples), 8)
        self.assertEqual(len(actor.records), 9)

    def test_no_phantom_action_during_hold(self):
        records = [(i, np.zeros(INPUTS), np.zeros(SIZE), 0., 0.) for i in [0, 3]]
        gains = np.array([1., 2., 4., 8.])
        b = batch(records, gains, gamma=.5, lam=1.)
        np.testing.assert_allclose(b['returns'], [4., 8.])
        with self.assertRaises(ValueError):
            batch(records[1:], gains)
        plain = [(i, x, a, p, v) for i, (_, x, a, p, v) in enumerate(records)]
        np.testing.assert_allclose(batch(plain, gains[:2])['returns'], gae(gains[:2], [0., 0.]))

    def test_one_update_changes_all_four_groups(self):
        net = JointNet()
        obs = torch.randn(96, INPUTS)
        with torch.no_grad():
            dist = net.distribution(obs)
            act = dist.sample()
            logp = dist.log_prob(act).sum(1)
        b = dict(obs=obs.numpy(), actions=act.numpy(), old_logp=logp.numpy(),
                 advantages=np.linspace(-2, 2, 96), returns=np.zeros(96))
        update(net, torch.optim.Adam(net.parameters(), lr=5e-5), [b])
        changes = net.actor[-1].weight.detach().reshape(4, 7, -1)
        self.assertTrue((changes.abs().amax(dim=(1, 2)) > 0).all())

    def test_moving_station_and_completion_credit(self):
        n = 200
        xyz = np.tile([.426, .265, 1.19], (n, 1))
        log = dict(grip_n=np.ones((n, 3)), mat_n=np.zeros(n), basket_xyz=xyz, dose=np.zeros(n),
                   fork_n=np.repeat([0., 4.], 100), pad_n=np.zeros(n), travel=np.zeros(n),
                   station_xy=np.zeros((n, 2)), qpos=np.zeros((n, 60)), ctrl=np.zeros((n, 45)))
        loads = np.zeros((n, 2, 3))
        missed = joint_rewards(log, loads, 2, False)
        log['station_xy'][100:, 0] = .010
        seated = joint_rewards(log, loads, 2, False)
        self.assertAlmostEqual(seated.sum()-missed.sum(), 1.)
        finished = joint_rewards(log, loads, 2, True)
        self.assertAlmostEqual(finished.sum()-seated.sum(), 10.)
        log['grip_n'][:] *= 8
        self.assertLess(joint_rewards(log, loads, 2, True).sum(), finished.sum())
