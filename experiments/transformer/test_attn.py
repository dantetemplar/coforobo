"""Synthetic tests for the deployment boundary, label alignment and decoder safety."""
from collections import deque
import inspect
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.transformer.attn_actor import TransformerActor
from experiments.transformer.attn_net import ActionTransformer, HIDDEN, KNOTS, LAGS, WIDTH, features
from experiments.common.proprio import Packet


def packet():
    return Packet(np.zeros(45), np.zeros(45), np.zeros(45),
                  np.tile([1., 0., 0., 0., 0., 0., 0., 0., 0., 9.81], (2, 1)), np.zeros((2, 33)))


def dummy():
    actor = TransformerActor.__new__(TransformerActor)
    actor.net = ActionTransformer().eval()
    actor.history = deque(maxlen=max(LAGS)+1)
    actor.touch = deque(maxlen=40)
    actor.start = np.zeros(45)
    actor.last = actor.start.copy()
    actor.code = np.zeros(6, np.float32)
    actor.increment = np.zeros(45)
    actor.deltas = deque()
    actor.last_basis = None
    actor.offset = 0
    actor.join = True
    actor.records = []
    return actor


class TransformerTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(485)
        torch.set_num_threads(1)

    def test_sensor_boundary_no_time_labels_or_world(self):
        self.assertEqual(list(inspect.signature(TransformerActor.act_packet).parameters),
                         ['self', 'rgb', 'packet', 'order'])
        self.assertEqual(set(Packet.__annotations__), {'q', 'dq', 'tau', 'imu', 'touch'})
        self.assertEqual(TransformerActor.__bases__, (object,))
        self.assertEqual(WIDTH, 221+45+6+7)
        m = dummy()
        p = packet()
        p.dq[20], p.tau[12], p.imu[1, 7] = .2, .4, 1.
        p.touch[:, 31] = [2., 4.]
        for _ in range(40):
            m.observe_packet(p)
        x = m.context(p).numpy()[0, -1]
        np.testing.assert_allclose(x[:221], np.r_[p.q, p.dq, p.tau, p.imu.ravel(), p.touch.ravel()])

    def test_causal_lag_stack_and_no_lookahead_touch(self):
        actor = dummy()
        p = packet()
        for k in range(50):
            p.q[0] = k
            p.touch[0, 3] = k
            history = actor.context(p).numpy()[0]
            actor.observe_packet(p)
            np.testing.assert_array_equal(history[:, 0], np.maximum(k-np.array(LAGS), 0))
        self.assertEqual(history[-1, 158], np.mean(np.arange(9, 49)))
        p.q[:] = 0
        self.assertEqual(history[-1, 0], 49)

    def test_multimodal_gradients(self):
        model = ActionTransformer().eval()
        x = torch.randn(2, len(LAGS), WIDTH, requires_grad=True)
        hidden, hold = model(x)
        self.assertEqual(tuple(hidden.shape), (2, HIDDEN))
        self.assertEqual(tuple(hold.shape), (2,))
        (hidden.square().mean()+hold.square().mean()).backward()
        for a, b in ((0, 45), (45, 90), (90, 135), (135, 155), (155, 221), (221, 266), (266, 272)):
            self.assertGreater(float(x.grad[:, :, a:b].abs().sum()), 0.)
        self.assertGreater(float(x.grad[:, 0].abs().sum()), 0.)

    def test_hold_keeps_history_but_not_motion_cursor(self):
        actor = dummy()
        actor.offset = 300
        actor.last[:] = .1
        with patch.object(actor.net, 'forward', return_value=(torch.zeros(1, HIDDEN), torch.ones(1))):
            chunk, _, _ = actor.act_packet(None, packet(), np.arange(45))
        np.testing.assert_array_equal(chunk, np.full((100, 45), .1))
        self.assertEqual(actor.offset, 300)
        self.assertEqual(len(actor.history), 1)
        self.assertTrue(actor.diagnostics()['waiting'][0])

    def test_readout_continuity_and_no_masking_of_gross_error(self):
        actor = dummy()
        # One-dimensional hidden state suffices to exercise the dense output contract.
        actor.weight = torch.zeros(1, 44*KNOTS*45)
        actor.bias = torch.zeros(44*KNOTS*45)
        knots = actor.bias.reshape(44, KNOTS, 45)
        knots[0, :, 15] = .004
        knots[0, :, 16] = -.003
        block = actor.decode(torch.ones(1), np.zeros(6))
        self.assertEqual(block.shape, (100, 45))
        np.testing.assert_allclose(block[0], np.zeros(45), atol=1e-10)
        np.testing.assert_allclose(block[-1, 15:17], [.004, -.003], atol=1e-9)
        actor.offset = 0
        knots[0, :, 15] = .028
        bad = actor.decode(torch.ones(1), np.zeros(6))
        self.assertGreater(abs(bad[0, 15]), .025)

    def test_deploy_without_motion_library_or_old_policy(self):
        from experiments.transformer.run_attn import DEFAULT
        if not (DEFAULT/'actor.pt').is_file():
            self.skipTest('Needs trained Transformer weights')
        loaded = []
        original = torch.load

        def restricted(path, *args, **kwargs):
            name = Path(path).name
            self.assertIn(name, ('actor.pt', 'vision.pt', 'dinov2_vits14_pretrain.pth'))
            loaded.append(name)
            return original(path, *args, **kwargs)

        with patch('torch.load', side_effect=restricted), patch('numpy.load', side_effect=AssertionError('old library')):
            model = TransformerActor(DEFAULT)
        self.assertIn('vision.pt', loaded)
        self.assertFalse(any(hasattr(model, k) for k in ('keys', 'values', 'visual_keys', 'teacher')))
        self.assertEqual(model.weight.shape, (HIDDEN, 44*KNOTS*45))

    def test_bad_packet_rejected_instead_of_fallback(self):
        p = packet()
        p.tau[0] = np.nan
        with self.assertRaises(ValueError):
            features(p.q[None], p.dq[None], p.tau[None], p.imu[None], p.touch[None],
                     np.zeros((1, 45)), np.zeros((1, 6)))
