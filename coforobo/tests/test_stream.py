"""Lightweight causal/command-space checks. Physical success is scored separately."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import numpy as np

from coforobo.world.robot import OUT

NIGHT = OUT / 'night'


@unittest.skipUnless(find_spec('torch') is not None, 'use the dino environment')
class StreamingTests(unittest.TestCase):
    def test_offline_gate_matches_two_frame_latch(self):
        import torch
        from coforobo.policies.probe_gru import gate_events
        signal = torch.tensor([[.9, .8, .91, .99, .95], [.9, .9, .9, .9, .9]])
        locked = torch.tensor([[False, False, False, False, True], [False, True, False, False, False]])
        expected = torch.tensor([[False, False, False, True, False], [False]*5])
        torch.testing.assert_close(gate_events(signal, locked), expected)

    def test_augmented_exposure_does_not_use_future_codes(self):
        import torch
        from coforobo.policies.train_gru_aug import perturb
        images = torch.full((8, 6, 2, 32, 40), .5)
        codes = torch.zeros(8, 6, 4)
        torch.manual_seed(870)
        a, b = perturb(images, codes)
        codes[:, 1:] = 999
        torch.manual_seed(870)
        c, d = perturb(images, codes)
        torch.testing.assert_close(a, c)
        torch.testing.assert_close(b, d)
        self.assertTrue((a >= 0).all() and (a <= 1).all())
        self.assertGreater(a.std().item(), .015)
        self.assertGreater(b.std().item(), .015)

    def test_patch_without_oracle(self):
        from coforobo.policies.stream_net import stereo_patch
        rng = np.random.default_rng(41321)
        image = rng.integers(0, 256, (2, 448, 544, 3), dtype=np.uint8)
        view = stereo_patch(image)
        self.assertEqual(view.shape, (2, 64, 80))
        image[:, :238] = 0
        np.testing.assert_array_equal(view, stereo_patch(image))

    def test_online_equals_causal_batch(self):
        import torch
        from coforobo.policies.stream_net import StreamNet
        torch.manual_seed(498)
        net = StreamNet().eval()
        x = torch.rand(3, 10, 2, 32, 40)
        q = torch.rand(3, 10, 45)
        code = torch.randn(3, 4)
        hidden = None
        with torch.no_grad():
            commands, gate, _ = net(x, q, code)
            for i in range(10):
                online, logit, hidden = net(x[:, i:i+1], q[:, i:i+1], code, hidden)
                torch.testing.assert_close(commands[:, i:i+1], online)
                torch.testing.assert_close(gate[:, i:i+1], logit)

    @unittest.skipUnless((NIGHT / 'stream_pilot.pt').exists(), 'train a pilot first')
    def test_no_change_equals_baseline_and_eyes_required(self):
        from coforobo.perception.dino_chunks import CHUNK, DinoChunks
        from coforobo.policies.run_stream import create_actor
        with np.load(OUT / 'dino_run.npz') as data:
            rgb = data['rgb'][1]
            history = data['qpos'][:CHUNK+1, 7:52]
        actor = create_actor('stream_pilot')
        actor.history.extend(history[:-1])
        expected, _, _ = DinoChunks.act(actor, rgb, history[-1])
        # The low-level route is shared, but the actor can see new frames
        # between decisions. A zero residual must retain the exact baseline.
        with patch.object(actor, 'condition', return_value=0.):
            window = np.vstack([actor.act(rgb, history[-1])[0]
                                for _ in range(CHUNK // actor.decision_ms)])
        np.testing.assert_allclose(window, expected, atol=1e-8)
        self.assertFalse(actor.committed)
        self.assertTrue(actor.needs_image)
        actor.locked = True
        actor.offset = actor.decision_ms
        self.assertFalse(actor.needs_image)
        self.assertEqual(actor.act(None, history[-1])[0].shape, (100, 45))
        actor.locked = False
        self.assertTrue(actor.needs_image)
        with self.assertRaisesRegex(ValueError, 'binocular'):
            actor.condition(np.zeros_like(rgb), history[-1])

    @unittest.skipUnless((NIGHT / 'tracks_3304.npz').exists(), 'collect offline slides first')
    def test_track_pairing(self):
        with np.load(NIGHT / 'tracks_3304.npz') as data:
            self.assertEqual(set(data.files), {'encoders', 'frames', 'codes', 'moved'})
            self.assertEqual(data['codes'].shape[-1], 4)
            self.assertEqual(data['encoders'].shape[-1], 45)
            self.assertFalse(data['moved'][:, 0].any())
            self.assertGreater(data['moved'][:, -1].sum(), 0)
            self.assertFalse(data['moved'][:, -1].all())
