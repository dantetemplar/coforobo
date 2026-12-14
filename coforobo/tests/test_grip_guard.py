import unittest

import numpy as np

from coforobo.policies.grip_guard import GripGuard, first_warning_ms


class GripGuardTests(unittest.TestCase):
    def setUp(self):
        self.target = np.array([0., .129, .065, -1.57, -.097, -1.57, -.097])

    def test_only_sustained_weak_or_skewed_closed_compression(self):
        for left, right in ((.002, .002), (.021, .009), (.009, .021), (0., 0.)):
            guard = GripGuard()
            actual = self.target.copy()
            actual[[3, 5]] += left, right
            normal = self.target.copy()
            normal[[3, 5]] += .014, .012
            for _ in range(5):
                self.assertFalse(guard.update(np.zeros(7), actual))
            for _ in range(2):
                self.assertFalse(guard.update(self.target, actual))
            self.assertFalse(guard.update(self.target, normal))
            for i in range(3):
                self.assertEqual(guard.update(self.target, actual), i == 2)
            self.assertTrue(guard.update(self.target, normal))

    def test_replay_alignment_and_no_future_frames(self):
        actions = np.zeros((4, 45))
        actions[:, 24:31] = self.target
        qpos = np.zeros((4, 60))
        qpos[1:, 31:38] = self.target
        qpos[1, [34, 36]] += .012
        self.assertIsNone(first_warning_ms(actions, qpos))
        self.assertEqual(first_warning_ms(actions, qpos, self.target), 80)
        qpos[1, [34, 36]] -= .012
        self.assertEqual(first_warning_ms(actions, qpos), 60)
        qpos[:, 52:] = np.nan
        self.assertEqual(first_warning_ms(actions, qpos), 60)

    def test_missing_telemetry_not_scored_as_no_warning(self):
        from coforobo.night.night_report import grip_section
        rows = [dict(index=1, method='dino', success=False),
                dict(index=2, method='dino', success=False, grip_warning_ms=5180),
                dict(index=2, method='stream_v1', success=True, grip_warning_ms=None)]
        html = grip_section(rows)
        self.assertIn('<td>2</td><td>1</td><td>0 / 1</td><td>1 / 1</td>', html)

    def test_archive_preserves_failed_control_repeatability(self):
        from coforobo.night.guard_check import ARCHIVE, inspect_trials, verify
        if not (ARCHIVE / '03_push_stream_v1.json').exists():
            self.skipTest('Guard experiment not recorded')
        refusal, control = inspect_trials(ARCHIVE)
        self.assertTrue(refusal['refused'] and refusal['command_match'])
        self.assertFalse(control['refused'])
        self.assertFalse(control['command_match'])
        self.assertGreater(control['max_action_difference_rad'], .001)
        with self.assertRaisesRegex(ValueError, 'diverged'):
            verify(ARCHIVE)

    def test_reject_invalid_shapes_and_nonfinite_encoders(self):
        for sample in (np.zeros(45), np.full(7, np.nan), np.full(7, np.inf)):
            with self.assertRaises(ValueError):
                GripGuard().update(self.target, sample)
        with self.assertRaises(ValueError):
            first_warning_ms(np.zeros((2, 45)), np.zeros((3, 60)))
