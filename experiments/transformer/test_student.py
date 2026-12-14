"""Causality, action semantics and feature isolation of the imitation policy."""
import inspect
import unittest
from unittest.mock import patch

import numpy as np
import torch

from coforobo.perception.dino_chunks import DinoChunks, expand
from experiments.transformer.run_student import challenge, stress
from experiments.transformer.student import Student
from experiments.transformer.student_data import TRAIN, VALID
from experiments.transformer.student_net import GripMemory, HandAction, MotorMemory


class StudentTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(142)
        torch.set_num_threads(1)

    def test_no_environment_or_teacher_override_in_interface(self):
        self.assertIs(Student.__bases__[0], DinoChunks)
        self.assertEqual(list(inspect.signature(Student.act).parameters), ['self', 'rgb', 'encoders'])
        self.assertEqual(list(inspect.signature(Student.observe_touch).parameters), ['self', 'hand'])
        self.assertTrue(set(TRAIN).isdisjoint(VALID))
        self.assertNotIn('combined_714825/00', TRAIN)

    def test_recurrent_inference_matches_training_and_no_future_frames(self):
        model = MotorMemory(width=16)
        x = torch.randn(4, 17, 100)
        q = torch.randn(4, 17, 45)
        model.fit_features(x, torch.randn(4, 17, 2))
        self.assertEqual(len(model.indices.unique()), 16)
        batch, gains = model(x, q)
        memory = None
        for k in range(17):
            value, gain = model(x[:, k:k+1], q[:, k:k+1], memory)
            memory = value[:, 0]
            torch.testing.assert_close(batch[:, k], memory)
            torch.testing.assert_close(gains[:, k], gain[:, 0])
        x[:, 5:] += 1e4
        q[:, 5:] -= 1e4
        torch.testing.assert_close(batch[:, :5], model(x, q)[0][:, :5])

    def test_no_station_latch(self):
        m = MotorMemory(width=8)
        with torch.no_grad():
            for p in m.parameters():
                p.zero_()
            m.action.bias.fill_(1.)
        states, gain = m(torch.zeros(1, 4, 8), torch.zeros(1, 4, 45))
        torch.testing.assert_close(states[0, :, 0], torch.tensor([.5, .75, .875, .9375]))
        self.assertTrue((gain == .5).all())

    def test_learned_hold_preserves_action_window(self):
        actor = Student.__new__(Student)
        actor.hand = HandAction()
        for p in actor.hand.parameters():
            p.data.zero_()
        actor.hand.net[-1].bias.data[1] = 4.
        actor.ablation = None
        actor.pressure = [np.zeros(33)]
        actor.last = np.arange(45)*.001
        actor.records = [(0., False, 0., 0., np.zeros(6))]
        actor.weights = np.ones(1)
        actor.offset = 200
        with patch.object(DinoChunks, 'act', side_effect=AssertionError('advanced motor bank')):
            chunk, _, _ = actor.act(None, np.zeros(45))
        self.assertTrue((chunk == actor.last).all())
        self.assertTrue(actor.records[-1][1])
        self.assertEqual(actor.offset, 200)

    def test_no_two_vote_quantization_of_pickup_updates(self):
        model = GripMemory()
        q = torch.zeros(1, 4, 45)
        weights = model(q, torch.tensor([[-2., 0., 1., 3.]]))
        self.assertEqual(weights.shape, (1, 4, 1))
        self.assertTrue(((weights > 0) & (weights < 1)).all())
        self.assertGreater(weights.std().item(), 0.)

    def test_smooth_action_decode_is_not_an_episode_schedule(self):
        from collections import deque
        actor = Student.__new__(Student)
        actor.basis = None
        actor.offset = 0
        actor.changes = deque()
        first = np.zeros(6)
        next_code = np.ones(6)
        size = len(expand(first))
        bank = np.random.default_rng(42).normal(size=(size, 45))
        actor.coefficients = np.repeat(bank[:, None], 121, axis=1)
        old = actor.decode(first)
        new = actor.decode(next_code)
        np.testing.assert_allclose(new[0], old[-1], atol=1e-12)
        for _ in range(6):
            new = actor.decode(next_code)
        np.testing.assert_allclose(new[-1], expand(next_code) @ bank, atol=1e-12)

    def test_unseen_fixture_moves_in_two_dimensions(self):
        pose = np.array([.38, .05, 45., -.003, .005])
        slide = challenge(917026, 1)
        track = slide.path(pose)
        self.assertGreater(slide.start, 7000)
        np.testing.assert_array_equal(track[0], pose[3:])
        np.testing.assert_allclose(track[-1], slide.destination)
        self.assertTrue((abs(track[-1]-track[0]) > 1e-5).all())
        self.assertLessEqual(abs(track).max(), .006)

    def test_random_disturbances_matched_across_ablation(self):
        for i in range(4):
            a, fa = stress(125, i, False, True)
            b, fb = stress(125, i, False, True)
            self.assertEqual((a, fa.start, fa.end), (b, fb.start, fb.end))
            c, fc = stress(125, i, True, True)
            self.assertFalse(c.moving)
            self.assertIsNone(fc)
            self.assertEqual(a.direction, c.direction)
