"""Optional CUDA graph parity tests; no physical success is inferred from this replay."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec('torch') is not None, 'requires PyTorch')
class AccelerationTests(unittest.TestCase):
    def test_sparse_readout_keeps_tiny_and_mixed_weights(self):
        from coforobo.perception.dino_chunks import sparse_readout
        rng = np.random.default_rng(814)
        dictionary = rng.normal(size=(5, 6, 12, 4)).astype(np.float32)
        for weights in ([0., 0., 1., 0., 0.], [1e-200, 1., 1e-70, 0., 0.],
                        [.25, .75, 0., 0., 0.], [.1, .2, .4, .2, .1]):
            w = np.asarray(weights)
            result = sparse_readout(w, dictionary)
            self.assertEqual(result.dtype, np.float64)
            np.testing.assert_allclose(result, np.tensordot(w, dictionary, axes=1), atol=1e-14)
        # If thresholding was used, even an isolated nonzero component could disappear.
        basis = np.eye(5).reshape(5, 5, 1, 1).astype(np.float32)
        self.assertEqual(sparse_readout(np.array([1., 1e-100, 0., 0., 0.]), basis)[1, 0, 0], 1e-100)
        with self.assertRaises(ValueError):
            sparse_readout(np.zeros(5), dictionary)

    def test_unavailable_cuda_is_not_silently_emulated(self):
        from coforobo.perception.dino_encoder import Dino
        with patch('torch.cuda.is_available', return_value=False):
            with self.assertRaisesRegex(RuntimeError, 'CUDA unavailable'):
                Dino.__new__(Dino).accelerate()

    def test_timing_validation(self):
        from coforobo.policies.profile_stream import summarize
        stats = summarize([10., 50., 95., 100., 111.], 100)
        self.assertEqual(stats['over_period'], 1)
        self.assertEqual(stats['median_ms'], 95.)
        for values in ([], [10., np.nan], [-.2]):
            with self.assertRaises(ValueError):
                summarize(values, 100)

    def test_cuda_graph_updates_every_image(self):
        import torch
        from coforobo.perception.dino_encoder import Dino, OUT, crop
        if not torch.cuda.is_available():
            self.skipTest('run make stream-gpu-check with CUDA')
        torch.set_num_threads(1)
        with np.load(OUT / 'night/demo_v1.npz') as data:
            pairs = np.stack([crop(a) for a in data['rgb'][[0, 1, -1]]])
        net = Dino()
        original = net(pairs)
        net.accelerate()
        with self.assertRaisesRegex(RuntimeError, 'already on CUDA'):
            net.accelerate()
        first = net(pairs[:1])
        saved = first.clone()
        for i in [2, 1, 0]:
            actual = net(pairs[i:i+1])
            self.assertFalse(actual.is_cuda)
            self.assertTrue(torch.isfinite(actual).all())
            self.assertLess(float((actual-original[i:i+1]).abs().mean()), .0001)
            self.assertLess(float((actual-original[i:i+1]).abs().max()), .005)
        torch.testing.assert_close(first, saved, atol=0., rtol=0.)
        torch.testing.assert_close(net(pairs), original, atol=.005, rtol=0.)
