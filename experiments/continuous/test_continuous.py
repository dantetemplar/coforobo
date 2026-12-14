"""Checks of causal history, continuous joint output and ablation boundaries."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
import torch

from experiments.feedback.air_feedback import Feedback, AXES, LIMITS
from experiments.transformer.cycle_transformer import intervention, Whole, LAGS
from experiments.transformer.motor_chart import polynomial, denoise
from experiments.common.proprio import Packet
from experiments.continuous.run_continuous import command
from experiments.continuous.stream_sight import basis, DIM


class ContinuousChecks(unittest.TestCase):
    def test_interpolated_joint_subspace(self):
        rng = np.random.default_rng(963)
        plans = rng.normal(size=(20, 2, 45))
        center, components, codes = basis(plans)
        self.assertEqual(codes.shape, (20, DIM))
        np.testing.assert_allclose(codes.mean(0), 0., atol=1e-10)
        a, b = codes[:2]

        def pred(z):
            return center+np.einsum('d,dij->ij', z, components)

        np.testing.assert_allclose(pred(.25*a+.75*b), .25*pred(a)+.75*pred(b))
        self.assertGreater(np.linalg.norm(pred(a)-pred(b)), .01)

    def test_chart(self):
        chart = dict(compress=np.eye(12, 3), decode=np.zeros((56, 12)), low=-1., high=1.)
        chart['decode'][1:4, :3] = np.eye(3)
        points = np.linspace(-2., 2., 72).reshape(6, 12)
        self.assertEqual(polynomial(points[:, :3]).shape, (6, 56))
        np.testing.assert_allclose(denoise(points, chart)[:, :3], np.clip(points[:, :3], -1, 1))

    def test_delay_and_masks(self):
        def packet(t):
            imu = np.zeros((2, 10))
            imu[:, 0] = 1.
            return Packet(np.zeros(45), np.zeros(45), np.ones(45)*t, imu, np.full((2,33), t/10))

        history = [(packet(t),) for t in range(100)]
        c = SimpleNamespace(controller=SimpleNamespace(history=history), domain=SimpleNamespace(lag_ms=4, rgb_lag_ms=38),
                            powder=None, trace=dict(ctrl=range(100), qpos=range(100)))
        actor = SimpleNamespace(act=lambda rgb, p, touch: (p.tau[0], touch[0,0]))
        with patch('experiments.continuous.run_continuous.camera', return_value=33) as cam:
            (tau, touch), live, seen = command(actor, c, None, 1, donor=55, replace_after=100)
            self.assertEqual((tau, live, seen), (96,33,55))
            self.assertAlmostEqual(touch, 7.65)
            self.assertEqual(cam.call_args.args[1], 0)
            self.assertEqual(command(actor,c,None,1,mute='touch')[0][1], 0.)
            self.assertEqual(command(actor,c,None,1,mute='torque')[0][0], 0.)
            self.assertEqual(history[96][0].tau[0], 96.)

    def test_reflex_modalities(self):
        weights = np.ones((6, 8))
        for mode in ('fusion', 'touch', 'torque'):
            f = Feedback(weights, mode=mode)
            for i in range(50):
                touch = None if mode == 'torque' else np.full(33, 1.+i*.03)
                torque = None if mode == 'touch' else np.full(7, i*.02)
                u = f.apply(np.zeros(45), touch, torque)
                self.assertTrue((abs(u[AXES]) <= LIMITS).all())
                self.assertEqual(np.count_nonzero(np.delete(u, AXES)), 0)
            self.assertLessEqual(np.abs(np.diff(f.trace, axis=0)).max(), .00150001)
            self.assertGreater(np.max(f.trace), 0.)

    def test_whole_intervention(self):
        a = torch.zeros(4, len(LAGS), 836)
        b = torch.arange(5)[:,None,None].expand(5,len(LAGS),836)
        alt = intervention(a, b, 1, 3)
        torch.testing.assert_close(alt[:, :, :708], a[:, :, :708])
        self.assertEqual(alt[:, -1, -1].tolist(), [2,3,4,4])
        self.assertEqual(a.count_nonzero(), 0)
        with torch.no_grad():
            net = Whole().eval()
            self.assertEqual(net(alt).shape, (4,3,45))
            torch.testing.assert_close(net(alt)[0], net(alt[:1])[0])
