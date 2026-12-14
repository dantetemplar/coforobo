"""Unit checks for matching trials and executing policy windows online."""
import unittest
from unittest.mock import Mock

import numpy as np

from coforobo.policies.chunk_bridge import ChunkBridge
from coforobo.night.night_pairs import paired
from coforobo.night.night_shift import verify


def trial(method, index, ok=True, suite='push'):
    reset = dict(method=method, seed=13, suite=suite, index=index, scene=[.38, .05, 45, 0, 0],
                 push=[1500, 5., -6.] if suite == 'push' else None)
    if ok:
        return dict(**reset, elapsed_ms=28199, dose=1., lift_mm=121., travel_mm=6., fork_n=10.,
                    hold_spread_mm=.13)
    return dict(**reset, failure='Failed seat')


class ComparisonTests(unittest.TestCase):
    def test_partial_pairs_never_inflate_rate(self):
        rows = [trial('dino', 0, False), trial('dino', 1), trial('dino', 2),
                trial('stream', 0), trial('stream', 1, False), trial('stream', 3),
                trial('stream', 2, suite='stationary')]
        rows[3]['stream_active_ms'] = 1800
        rows[4]['stream_active_ms'] = 1300
        summary = paired(dict(enumerate(rows)))['stream']
        self.assertEqual(summary['stationary']['pairs'], 0)
        push = summary['push']
        self.assertEqual(push['pairs'], 2)
        for field in ('improved', 'regressed', 'baseline_only', 'candidate_only', 'early'):
            self.assertEqual(push[field], 1)
        self.assertEqual(push['median_delay_ms'], 300)
        self.assertEqual(push['failures'][0]['index'], 1)

    def test_force_comparison_uses_common_successes_only(self):
        from coforobo.night.servo_series import compare_servo
        stock = trial('stock', 0)
        changed = trial('adaptive', 0)
        changed['fork_n'] = 8.5
        trials = [stock, changed, trial('adaptive', 1, False), trial('stock', 1), trial('stock', 2)]
        score = compare_servo(dict(enumerate(trials)))['push']
        self.assertEqual(score['stock_fork_median_N'], 10.)
        self.assertEqual(score['adaptive_fork_median_N'], 8.5)
        self.assertEqual(score['pairs'], 2)
        self.assertEqual(score['regressed'], 1)
        self.assertEqual(score['baseline_only'], 1)

    def test_inconsistent_resets_and_duplicates_are_rejected(self):
        a, b = trial('dino', 0), trial('stream', 0)
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            paired({'a': a, 'b': a})
        b['push'][1] += .001
        with self.assertRaisesRegex(ValueError, 'Different physical'):
            paired({'a': a, 'b': b})
        with self.assertRaisesRegex(RuntimeError, 'Unpaired'):
            verify({'a': a, 'b': b})

    def test_reject_bad_scores(self):
        for key, value in [('dose', .9999), ('fork_n', 12.001), ('travel_mm', 8.001),
                           ('lift_mm', np.nan), ('elapsed_ms', 28198), ('hold_spread_mm', 6)]:
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, 'Invalid positive'):
                verify({'a': dict(trial('dino', 0), **{key: value})})


class BridgeTests(unittest.TestCase):
    def setUp(self):
        self.policy = Mock(spec=['act', 'remember', 'start', 'needs_image'])
        self.policy.start = np.zeros(45)
        self.policy.needs_image = True
        self.camera = Mock(return_value=(object(), None))
        self.bridge = ChunkBridge(self.policy, self.camera, .02)

    def test_arbitrary_windows_and_sparse_observations(self):
        # Two short windows followed by a long one; at the boundary the
        # first command must continue from the last command sent to WBC.
        targets = np.tile(np.arange(1400)[:, None] * .0001, (1, 45))
        self.policy.act.side_effect = [(w, np.array([.5, .2]), 1.)
                                       for w in np.split(targets, [100, 200])]
        for k in range(70):
            self.policy.needs_image = k != 5
            measured = np.full(45, k*.001)
            result = self.bridge.step(measured)
            np.testing.assert_array_equal(result, targets[20*k+19])
        self.assertEqual(self.policy.remember.call_count, 1400)
        self.assertEqual(self.policy.act.call_count, 3)
        self.assertIsNone(self.policy.act.call_args_list[1].args[0])
        self.assertEqual(self.camera.call_count, 2)
        self.assertEqual(self.bridge.telemetry()['image_ms'], [0, 200])
        self.assertLess(max(self.bridge.telemetry()['action_jump_rad']), .00011)

    def test_bad_windows_stop_before_action(self):
        for window in (np.zeros((19, 45)), np.zeros((20, 42)), np.full((100, 45), np.nan)):
            self.policy.act.return_value = window, np.ones(3), 0.
            with self.assertRaisesRegex(ValueError, 'Invalid policy'):
                self.bridge.step(self.policy.start)
        self.policy.act.return_value = np.full((100, 45), .026), np.ones(3), 0.
        with self.assertRaisesRegex(RuntimeError, 'Discontinuous'):
            self.bridge.step(self.policy.start)
        self.policy.remember.assert_not_called()
