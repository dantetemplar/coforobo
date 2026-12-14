"""Protocol invariants for the causal motor-choice and on-mat recovery studies."""
from dataclasses import replace
import unittest

import numpy as np

from experiments.paired.paired_lift import score
from experiments.paired.paired_scene import ANCHORS, N, look, station
from experiments.paired.regrasp_policy import features
from experiments.paired.regrasp_study import TEST, TRAIN


class Paired(unittest.TestCase):
    def test_only_holder_changes(self):
        for seed in range(50):
            for i in range(0, N, 2):
                a, b = station(seed, i), station(seed, i+1)
                self.assertEqual(replace(a, pose=b.pose), b)
                self.assertEqual(a.pose[3:], b.pose[3:])
                self.assertNotEqual(a.pose[:3], b.pose[:3])
                self.assertFalse(a.pulse)
                if i in (4, 12):
                    self.assertEqual(a.pose[:2], b.pose[:2])
        for bad in (np.nan, -1., 5.):
            with self.assertRaises(ValueError):
                station(1, 0, jitter=bad)

    def test_only_motor_indices_are_commanded(self):
        m, _ = station(11, 0).build()
        first = look(m)
        from coforobo.world.pickup_bc import place
        place(m, ANCHORS[1])
        second = look(m)
        np.testing.assert_array_equal(first[:, 7:52], second[:, 7:52])
        self.assertNotEqual(first[0, 53], second[0, 53])
        self.assertEqual(m.neq, 0)
        self.assertAlmostEqual(m.body('basket').mass.item(), .380)

    def test_lift_grading(self):
        q = np.zeros((300, 67))
        q[:, 55] = 1.065
        q[20:, 55] += .12
        w = dict(qpos=q, grip_n=np.ones((300, 3)), mat_n=np.zeros(300), fork_n=np.zeros(300))
        self.assertTrue(score(w)['success'])
        self.assertFalse(score(w, 'Interrupted')['success'])
        w['grip_n'][40, 2] = .2
        self.assertFalse(score(w)['success'])
        w['grip_n'][40, 2] = 1.
        w['mat_n'][-1] = 2.
        self.assertFalse(score(w)['success'])

    def test_modality_ablation_and_route_split(self):
        self.assertFalse(set(TEST) & set(TRAIN))
        sample = np.zeros((20, 54))
        changed = sample.copy()
        changed[0, -1] = 1.
        np.testing.assert_array_equal(features(sample, 'motors'), features(changed, 'motors'))
        self.assertTrue(np.any(features(changed, 'touch')))
        changed[0, 1] = .2
        np.testing.assert_array_equal(features(changed, 'touch'), features(changed, 'fusion')[420:])
        with self.assertRaises(ValueError):
            features(np.zeros((20, 55)), 'fusion')
