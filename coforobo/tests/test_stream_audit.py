"""Sparse capture integrity and motor-only reconstruction."""
import unittest
import numpy as np

from coforobo.night.audit_stream import events, audit, drive_audit
from coforobo.render.stream_video import frame_times, sparse_index
from coforobo.world.robot import OUT

PATH = OUT / 'night/demo_v1.npz'


class VideoTimeline(unittest.TestCase):
    def test_friction_overload_not_hidden_by_normal_load(self):
        from coforobo.night.force_audit import describe
        vectors = np.zeros((60, 3))
        vectors[:, 2] = 10.
        vectors[:10, 0] = 9.
        vectors[10:20, 0] = -9.
        vectors[20:40, 0] = 9.
        summary = describe(vectors[:, 2], vectors, 12.)
        self.assertEqual(summary['normal_peak_N'], 10.)
        self.assertEqual(summary['peak_window_start_ms'], 20)
        self.assertEqual(summary['over_limit_ms'], 20)
        self.assertAlmostEqual(summary['vector_20ms_peak_N'], np.hypot(10., 9.))
        with self.assertRaisesRegex(ValueError, 'complete'):
            describe(vectors[:-1, 2], vectors[:-1], 12.)

    def test_dual_force_verdict_requires_both_contacts(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from coforobo.night.dual_load import verdict
        row = dict(mode='stock', scene=[.38, .05, 44., .004, .003], push=None, relief_mm=0, fork_n=10.)
        with TemporaryDirectory() as d:
            path = Path(d) / 'trial.npz'
            normal = np.tile([10., 4.], (28200, 1))
            for fork, pad, expected in [(0, 0, True), (9, 0, False), (0, 5, False)]:
                vectors = np.zeros((28200, 2, 3))
                vectors[:, :, 2] = normal
                vectors[:20, :, 0] = [fork, pad]
                np.savez(path, normal=normal, measured=vectors, manual=vectors, dt=.001, mode='stock',
                         scene=row['scene'], push=[], relief_mm=np.zeros(len(normal)))
                result = verdict(row, path)
                self.assertTrue(result['native'])
                self.assertEqual(result['dual'], expected)
            self.assertFalse(verdict(dict(row, failure='Failed hold'), path)['dual'])

    def test_load_medians_only_compare_completed_pairs(self):
        from coforobo.night.dual_load import paired
        ok = dict(scene=[1, 2], push=None, score=dict(native=True, dual=True,
                  fork=dict(vector_20ms_peak_N=10, vector_1ms_peak_N=12.1), button=dict(vector_1ms_peak_N=4)))
        failed = dict(ok, score=dict(native=False, dual=False))
        rows = {(0, 'stationary', 'stock'): ok, (0, 'stationary', 'observer'): failed,
                (1, 'stationary', 'observer'): ok}
        a, b = paired(rows)
        self.assertEqual((a['pairs'], a['dual'], b['dual']), (1, 1, 0))
        self.assertIsNone(a['median_N'])
        self.assertEqual(a['instantaneous'], 0)
        rows[0, 'stationary', 'observer'] = dict(ok, scene=[2, 1])
        with self.assertRaisesRegex(ValueError, 'Mismatched'):
            paired(rows)

    def test_earlier_wrist_profile_requires_encoder_evidence(self):
        from coforobo.night.dual_load import EARLY_MODES, EarlyObserver, cases, replay_relief
        from coforobo.world.wrist_observer import CHECKPOINT, WristObserver
        self.assertEqual(len(set(cases(EARLY_MODES))), 18)
        regular, early = WristObserver(CHECKPOINT), EarlyObserver(CHECKPOINT)
        target = np.zeros((500, 7))
        target[:, 1] = .129
        measured = target.copy()
        from coforobo.world.wrist_observer import CHANNELS
        w = regular.weights
        measured[:, CHANNELS] -= .001*(6.-regular.intercept)*w/(w @ w)
        self.assertAlmostEqual(regular.fraction(target[0], measured[0]), 0.)
        self.assertAlmostEqual(early.fraction(target[0], measured[0]), .125)
        relief = replay_relief(target, measured, 'early')
        self.assertAlmostEqual(relief[0], .022*.125*1.4)
        self.assertGreater(relief[-1], .174)
        self.assertLess(relief.max(), 1.4)
        target[:, 1] = 0.
        self.assertFalse(replay_relief(target, measured, 'early').any())

    def test_slow_motion_has_no_future_frames(self):
        samples = np.array([0, 1200, 1300, 1400, 1500, 1600, 1700, 2400])
        ticks = list(frame_times(28200, 1710))
        self.assertEqual(len(ticks), 705 + 75)
        for ms, slow in ticks:
            index = sparse_index(samples, ms)
            self.assertLessEqual(samples[index], ms)
            self.assertEqual(slow, 1520 <= ms < 2520)
        with self.assertRaises(ValueError):
            sparse_index(samples, -1)
        self.assertEqual(len(list(frame_times(28200, None))), 705)

    def test_no_confirmation_or_misaligned_observations(self):
        activated = np.arange(282) >= 20
        log = dict(dt=.001, chunk_ms=100, ctrl=np.empty(28200), image_ms=np.array([0, 100]),
                   rgb=np.zeros((2, 2, 448, 544, 3), dtype=np.uint8), stream_active=activated,
                   stream_locked=np.arange(282) >= 36, stream_confidence=activated.astype(float),
                   stream_code=np.empty((282, 6)))
        with self.assertRaisesRegex(ValueError, 'two-frame'):
            events(log)
        log['stream_confidence'][19] = .9
        self.assertEqual(events(log)['activated_ms'], 2000)
        log['image_ms'][1] = 50
        with self.assertRaisesRegex(ValueError, 'sparse'):
            events(log)

    @unittest.skipUnless(PATH.exists(), 'requires saved stream_v1 physical trial')
    def test_edited_motor_command_is_rejected(self):
        with np.load(PATH) as data:
            q = data['qpos'][:1, :52]
            v = data['qvel'][:1, :51]
            ctrl = data['ctrl'][:1].copy()
        ctrl[0, 21] += .2
        with self.assertRaisesRegex(ValueError, 'recorded motor controls'):
            drive_audit(q[:, 7:], q[0, 7:], q, v, ctrl)

    @unittest.skipUnless(PATH.exists(), 'requires saved stream_v1 physical trial')
    def test_physical_record(self):
        report = audit(PATH)
        self.assertGreater(report['shift_mm'], 5.)
        self.assertGreaterEqual(report['delay_ms'], 0)
        self.assertGreater(report['final_lift_mm'], 110.)
        self.assertLess(report['replay_max_error'], 1e-6)
