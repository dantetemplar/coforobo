"""Ablation integrity and deterministic sensor stress tests."""
from importlib.util import find_spec
import unittest

import numpy as np


@unittest.skipUnless(find_spec('torch') is not None, 'use the dino environment')
class SensorTests(unittest.TestCase):
    def test_fifo_never_sees_future_frame(self):
        from coforobo.night.delay_series import FrameDelay
        for lag in (0, 100, 300, 600):
            queue = FrameDelay(lag)
            for i in range(10):
                value = np.full((2, 4, 4), i)
                received = queue(value)
                value.fill(-1)
                np.testing.assert_array_equal(received, max(0, i-lag//100))
        with self.assertRaises(ValueError):
            FrameDelay(-100)

    def test_lag_matrix_counts_only_matched_triplets(self):
        from coforobo.night.delay_series import summary, timing, jobs
        self.assertEqual(len(list(jobs())), 36)
        rows = [dict(index=0, suite='late', delay=lag, push=timing([1500, 6., 4.], True, 0),
                     scene=[.38, .05, 44., 0., 0.], dose=1., stream_active_ms=3000+lag)
                for lag in (0, 100, 300)]
        self.assertTrue(all(r['total'] == 0 for r in summary(rows[:2])))
        self.assertEqual(summary(rows)[-1]['response_ms'], 450)
        rows[-1]['push'][1] += .2
        with self.assertRaisesRegex(ValueError, 'Mismatched'):
            summary(rows)

    def test_edge_study_uses_only_complete_pairs(self):
        from coforobo.night.edge_series import jobs, summary
        self.assertEqual(len(set(jobs())), 36)
        row = dict(push=[3050, 6., 4.], scene=[.38, .05, 44., 0., 0.], stream_locked_ms=3600)
        rows = {(0, 'stale', 'base'): dict(row, failure='missed')}
        self.assertTrue(all(not r['n'] for r in summary(rows)))
        rows[0, 'stale', 'extended'] = dict(row, dose=1., stream_active_ms=3800, stream_locked_ms=4000)
        base, extended = [r for r in summary(rows) if r['suite'] == 'stale']
        self.assertEqual((base['success'], extended['success']), (0, 1))
        self.assertEqual((extended['signals'], extended['lock_ms']), (1, 4000))
        rows[0, 'stale', 'base']['push'] = [3051, 6., 4.]
        with self.assertRaisesRegex(ValueError, 'Mismatched'):
            summary(rows)

    def test_extended_window_does_not_override_thumb(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import torch
        from coforobo.policies.run_stream import StreamingActor
        net = SimpleNamespace(mean=torch.zeros(45), scale=torch.ones(45))
        self.assertEqual(StreamingActor.elbow_lock_z, 1.5)
        for elbow, thumb, cutoff, expected in [(2., 0., 1.5, True), (2., 0., 3., False),
                                                (3.1, 0., 3., True), (2., -6.1, 3., True)]:
            mock = SimpleNamespace(initial=True, locked=False, net=net, elbow_lock_z=cutoff,
                                   residual_pixels=Mock(side_effect=RuntimeError('requested')))
            q = np.zeros(45)
            q[20], q[25] = elbow, thumb
            if expected:
                self.assertEqual(StreamingActor.condition(mock, None, q), 0.)
            else:
                with self.assertRaisesRegex(RuntimeError, 'requested'):
                    StreamingActor.condition(mock, None, q)
            self.assertEqual(mock.locked, expected)
            self.assertEqual(mock.residual_pixels.called, not expected)

    def test_joint_fifo_never_delays_lock(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import torch
        from coforobo.night.delay_series import FrameDelay
        from coforobo.policies.run_stream import StreamingActor
        frames = FrameDelay(600)
        joints = FrameDelay(600)
        mock = SimpleNamespace(initial=True, locked=False, elbow_lock_z=3., hidden=None,
                               last_confidence=0., committed=False, deltas=[],
                               residual_pixels=frames,
                               residual_encoders=Mock(side_effect=lambda q: torch.from_numpy(joints(q.numpy()))))
        net = Mock(mean=torch.zeros(45), scale=torch.ones(45))
        net.return_value = (torch.zeros(1, 1, 4), torch.tensor([-5.]), None)
        mock.net = net
        rgb = np.arange(2*64*80).reshape(2, 64, 80).astype(np.uint8)
        rgb[1] = 0xff-rgb[1]
        for i in range(10):
            q = np.zeros(45)
            q[4] = i
            rgb[0, :2, :2] = i
            StreamingActor.condition(mock, rgb, q)
            x, enc = net.call_args.args[:2]
            self.assertAlmostEqual(float(x[0, 0, 0, 0, 0])*255, max(0, i-6), places=5)
            self.assertEqual(float(enc[0, 0, 4]), max(0, i-6))
        q[25] = 7.
        self.assertEqual(StreamingActor.condition(mock, rgb, q), 0.)
        self.assertTrue(mock.locked)
        self.assertEqual(mock.residual_encoders.call_count, 10)
        self.assertEqual(net.call_count, 10)

    def test_sync_study_uses_separate_seed_and_equal_cutoffs(self):
        from coforobo.night.edge_series import EDGE, SYNC, jobs, summary
        self.assertNotEqual(SYNC.seed, EDGE.seed)
        self.assertEqual(set(SYNC.limits.values()), {3.})
        self.assertEqual(set(SYNC.suites.values()), {600})
        self.assertEqual(len(set(jobs(SYNC))), 24)
        row = dict(push=None, scene=[.38, .05, 44., 0., 0.], dose=1., stream_locked_ms=4000)
        rows = {(0, 'stationary', 'live'): row,
                (0, 'stationary', 'matched'): dict(row, stream_active_ms=3000)}
        table = summary(rows, SYNC)
        self.assertEqual([r['signals'] for r in table if r['suite'] == 'stationary'], [0, 1])

    def test_only_initial_rgb_is_shared(self):
        from coforobo.policies.stream_ablation import SharedStart
        start = SharedStart()
        control, test = start.sensor(), start.sensor()
        image = np.zeros((2, 32, 32, 3), np.uint8)
        changed = image.copy()
        changed[0, 0, 0] = 1
        control(image)
        control(image)
        np.testing.assert_array_equal(test(changed), image)
        np.testing.assert_array_equal(test(changed), image)
        np.testing.assert_array_equal(test(changed), changed)
        with self.assertRaisesRegex(RuntimeError, 'Initial views'):
            start.sensor()(image+5)

    def test_recorded_intervention(self):
        from coforobo.policies.stream_ablation import contrast
        arm = np.zeros((2000, 7))
        static = np.zeros((4, 2, 32, 32), np.uint8)
        moved = static.copy()
        moved[-2:] = 10
        live = dict(crops=moved, used=moved, arm=arm.copy())
        sham = dict(crops=moved, used=static, arm=arm.copy())
        traces = dict(control=dict(crops=static), live=live, sham=sham)
        live['arm'][1700:, 0] = .05
        result = contrast(traces, [1500, 6, 8])
        self.assertEqual(result['altered_frames'], 2)
        self.assertEqual(result['first_difference_ms'], 1700)
        sham['arm'][170] = .001
        with self.assertRaisesRegex(ValueError, 'Pre-push'):
            contrast(traces, [1500, 6, 8])
        sham['arm'][170] = 0
        sham['used'] = moved
        with self.assertRaisesRegex(ValueError, 'Substitution'):
            contrast(traces, [1500, 6, 8])

    def test_augmented_pairs_preserve_eye_order_and_shape(self):
        from coforobo.perception.cache_sensor import RECIPES, augment, compress_patch
        pair = np.full((2, 144, 176, 3), 27, dtype=np.uint8)
        pair[1] = 170
        for algorithm in RECIPES:
            x = augment(pair, algorithm, np.random.default_rng(4110))
            self.assertEqual(x.shape, pair.shape)
            self.assertEqual(x.dtype, np.uint8)
            self.assertGreater(x[1].mean(), x[0].mean()+90)
            np.testing.assert_array_equal(x, augment(pair, algorithm, np.random.default_rng(4110)))
        np.testing.assert_allclose(compress_patch(pair, 95), pair, atol=1)

    def test_shared_baseline_is_not_counted_twice(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from coforobo.perception.sensor_series import BASE, baseline_directory, jobs, name, noise_key, report, reuse_base
        from coforobo.tests.test_night import trial
        with TemporaryDirectory() as root:
            base = Path(root) / 'sensors_stream_aug1_1234'
            experiment = Path(root) / 'sensors_stream_aug2_1234'
            base.mkdir()
            experiment.mkdir()
            with self.assertRaisesRegex(ValueError, 'uniquely'):
                reuse_base(experiment, base, 1234, 1)
            for job in jobs('stream_aug2', 1234, 1):
                method, suite, seed, index, profile = job
                row = trial(method, index, ok=True, suite=suite)
                row.update(seed=seed, key=noise_key(seed, index, suite), profile=profile, checkpoint='same')
                path = (base if method == BASE else experiment) / (name(*job)+'.json')
                path.write_text(json.dumps(row))
            reuse_base(experiment, base, 1234, 1)
            self.assertEqual(baseline_directory(experiment), base)
            self.assertFalse(list(experiment.glob('stream_v1*.json')))
            with patch('coforobo.perception.sensor_series.checkpoint_sha', return_value='same'):
                result = report(experiment, 'stream_aug2', 1234, 1, complete=True)
                self.assertEqual(result['combined']['push']['pairs'], 1)
            with patch('coforobo.perception.sensor_series.checkpoint_sha', return_value='other'):
                with self.assertRaisesRegex(ValueError, 'Checkpoint changed'):
                    report(experiment, 'stream_aug2', 1234, 1)

    def test_can_compare_two_distinct_candidate_versions(self):
        from coforobo.perception.sensor_series import jobs, summary
        from coforobo.tests.test_night import trial
        reference, candidate = 'stream_aug2', 'stream_aug3'
        matrix = list(jobs(candidate, 6557, 1, reference=reference))
        self.assertEqual({row[0] for row in matrix}, {reference, candidate})
        rows = {}
        for method, suite, seed, index, profile in matrix:
            row = trial(method, index, suite=suite)
            row.update(seed=seed, profile=profile, stream_active_ms=1900 if method == reference else None)
            rows[(method, suite, index, profile)] = row
        score = summary(rows, candidate, reference)['combined']['stationary']
        self.assertEqual((score['base_active'], score['active'], score['pairs']), (1, 0, 1))

    def test_sensor_noise_key_tracks_exposure_not_sampling_count(self):
        from coforobo.perception.sensor_series import camera, noise_key
        key = noise_key(6317, 0, 'push')
        full = camera('combined', key)
        sparse = camera('combined', key)
        pair = np.full((2, 64, 80, 3), 120, np.uint8)
        first = full(pair, 1200)
        for ms in range(1300, 2400, 100):
            full(pair, ms)
        last = full(pair, 2400)
        self.assertFalse(np.array_equal(first, last))
        np.testing.assert_array_equal(last, sparse(pair, 2400))
        self.assertFalse(np.array_equal(last, camera('combined', noise_key(6317, 1, 'push'))(pair, 2400)))

    def test_sensor_comparison_is_paired_by_profile(self):
        from coforobo.perception.sensor_series import jobs, summary
        from coforobo.tests.test_night import trial
        candidate = 'stream_aug1'
        matrix = list(jobs(candidate, 6317, 2))
        self.assertEqual(len(matrix), 16)
        rows = {}
        for method, suite, seed, index, profile in matrix:
            ok = profile == 'clean' or method == candidate
            row = trial(method, index, ok, suite)
            row.update(seed=seed, profile=profile)
            rows[(method, suite, index, profile)] = row
        del rows[(candidate, 'push', 1, 'combined')]
        table = summary(rows, candidate)
        self.assertEqual(table['clean']['push']['pairs'], 2)
        self.assertEqual(table['clean']['push']['improved'], 0)
        self.assertEqual(table['combined']['push']['pairs'], 1)
        self.assertEqual(table['combined']['push']['improved'], 1)
        self.assertEqual(table['combined']['stationary']['improved'], 2)

    def test_single_visual_regime_per_observation(self):
        from coforobo.perception.dino_chunks import visual_cost
        reference = np.array([[0., 0.], [2., 2.], [3., 3.]])
        alternate = np.array([[1., 1.], [0., .1], [4., 4.]])
        view = np.zeros(2)
        np.testing.assert_array_equal(visual_cost(reference, view), [0., 4., 9.])
        # The alternate bank's second key fits much better. It must not be
        # cherry-picked when the observation globally matches the clean bank.
        np.testing.assert_array_equal(visual_cost(reference, view, [alternate]), [0., 4., 9.])
        np.testing.assert_allclose(visual_cost(reference, alternate[0], [alternate]), [0., .905, 9.])

    def test_batch_and_single_corruption_agree(self):
        from coforobo.perception.sensor_stress import PROFILES, corrupt
        images = np.random.default_rng(42).integers(0, 256, (2, 2, 64, 80, 3), np.uint8)
        for profile in PROFILES:
            rng = np.random.default_rng(7576)
            batch = corrupt(images, profile, np.random.default_rng(7576))
            online = np.stack([corrupt(pair, profile, rng) for pair in images])
            np.testing.assert_array_equal(batch, online)
            self.assertEqual(batch.dtype, np.uint8)
            self.assertEqual(np.array_equal(batch, images), profile == 'clean')
