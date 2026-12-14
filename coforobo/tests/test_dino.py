"""Tests for the detector-free actor; run with the dino extra and Makefile targets."""
from importlib.util import find_spec
import os
import unittest
from unittest.mock import patch

import numpy as np

from coforobo.world.robot import OUT, ROBOT

READY = (ROBOT == 'h2' and find_spec('torch') is not None and
         all((OUT / path).exists() for path in ('dino_chunks.pt', 'dino_run.npz', 'dino_history.npy')))


@unittest.skipUnless(READY, 'run make dino-check with torch and trained weights')
class DinoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from coforobo.perception.dino_chunks import DinoChunks
        torch.set_num_threads(2)
        cls.actor = DinoChunks()
        with np.load(OUT / 'dino_run.npz') as data:
            cls.images = data['rgb']
            cls.joints = data['qpos'][:, 7:52]
            cls.scene = data['truth']
            cls.attention = data['attention']

    def setUp(self):
        self.actor.memory = None
        self.actor.distance = np.inf
        self.actor.history.clear()

    def test_motor_replay_independent_of_actor(self):
        import mujoco as mj
        from coforobo.world.pickup import SCENE
        from coforobo.world.pickup_bc import place
        model = mj.MjModel.from_xml_path(str(SCENE))
        place(model, self.scene[:3])
        model.body('grinder').pos[:2] += self.scene[3:]
        d = mj.MjData(model)
        d.qpos[7:52] = self.actor.start
        with np.load(OUT / 'dino_run.npz') as data:
            commands, expected = data['ctrl'], data['qpos']
            self.assertTrue(data['steady'][-1500:].all())
            self.assertEqual(data['dose'][-1], 1.)
        worst = 0.
        for control, pose in zip(commands, expected, strict=True):
            worst = max(worst, abs(d.qpos-pose).max())
            d.ctrl[:] = control
            mj.mj_step(model, d)
        self.assertLess(worst, 1e-6)
        self.assertGreater(d.qpos[55] - expected[0, 55], .11)

    def test_blind_or_duplicate_frame_fails(self):
        for image in [np.zeros_like(self.images[0]), np.repeat(self.images[1, :1], 2, 0)]:
            with self.assertRaisesRegex(ValueError, 'binocular'):
                self.actor.act(image, self.actor.start)

    def test_sensor_history_not_cursor(self):
        # Visit observations in arbitrary order, not rollout order. Joint and
        # visual keys can even be permuted as long as values stay paired.
        from coforobo.perception.dino_chunks import CHUNK, HISTORY
        actor = self.actor
        actor.observe(self.images[1])
        for index in (12, 4, 17, 8, 2):
            i = index*CHUNK
            actor.history.clear()
            actor.history.extend(self.joints[max(0, i-max(HISTORY)):i])
            chunk, weights, _ = actor.act(self.images[index], self.joints[i])
            self.assertEqual(chunk.shape, (CHUNK, 45))
            np.testing.assert_allclose(weights, self.attention[index], atol=1e-4)
            with (patch.object(actor, 'keys', actor.keys[:, ::-1]),
                  patch.object(actor, 'visual_keys', actor.visual_keys[::-1]),
                  patch.object(actor, 'values', actor.values[::-1])):
                reordered, _, _ = actor.act(self.images[index], self.joints[i])
            np.testing.assert_allclose(reordered, chunk, atol=1e-6)

    def test_stale_stereo_during_motion(self):
        actor = self.actor
        actor.observe(self.images[1])
        actor.history.extend(self.joints[10200:12000])
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            actor.act(self.images[0], self.joints[12000])

    @unittest.skipUnless(os.environ.get('MUJOCO_GL') == 'egl', 'requires EGL')
    def test_counterfactual(self):
        from coforobo.policies.run_dino import evaluate
        # Change only the observations; keep reset conditions and referee
        # identical. Disable the old planners and pose estimators in both runs.
        scene = np.array([.371, .042, 40., -.004, .002])
        self.assertFalse(np.allclose(scene, self.scene))
        with (patch('coforobo.world.pickup_motion.ik', side_effect=AssertionError('IK leak')),
              patch('coforobo.perception.head_camera.estimate', side_effect=AssertionError('detector leak')),
              patch('coforobo.perception.stereo_model.StereoNet.__call__', side_effect=AssertionError('pose leak')),
              patch('coforobo.policies.motor_policy.MotorPolicy.act', side_effect=AssertionError('teacher leak')),
              patch('coforobo.world.pickup.PickupCycle.move', side_effect=AssertionError('script leak'))):
            actual = evaluate([scene])[0]
            other = iter(self.images)
            stale = evaluate([scene], ablation=lambda _: next(other))[0]
        self.assertNotIn('failure', actual)
        self.assertEqual(actual['dose'], 1.)
        self.assertIn('failure', stale)
