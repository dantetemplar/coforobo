"""Use recorded WBC signals to exercise independent success and failure gates."""
import unittest
import numpy as np

from coforobo.night.audit_warp import NIGHT, check, compare, limits, load

BASE = NIGHT / 'warp_full_baseline.npz'
COMPLIANT = NIGHT / 'warp_compliant_1.npz'


@unittest.skipUnless(COMPLIANT.exists() and BASE.exists(), 'requires paired Warp telemetry')
class WarpAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good = load(COMPLIANT)
        cls.base = load(BASE)

    def test_solver_transfer_reproduces_rectangular_pulse(self):
        from coforobo.policies.solver_transfer import force_profile
        pulse = force_profile([1980, -7.88, 8.127])
        expected = np.asarray([-7.88, 8.127], dtype=np.float32)
        self.assertEqual(pulse.shape, (28200, 2))
        np.testing.assert_array_equal(pulse[1980:2000], np.tile(expected, (20, 1)))
        self.assertFalse(pulse[:1980].any() or pulse[2000:].any())
        self.assertFalse(force_profile(None).any())
        for bad in ([1981, 3., 1.], [1980, 0., 0.], [1980, 0., 16.]):
            with self.assertRaises(ValueError):
                force_profile(bad)

    def test_first_order_lead_is_local_causal_and_bounded(self):
        from coforobo.policies.solver_transfer import right_lead
        previous = np.zeros(45)
        target = np.full(45, .001)
        target[31:33] = [.5, -.5]
        actual = right_lead(previous, target)
        np.testing.assert_array_equal(actual[:31], target[:31])
        np.testing.assert_array_equal(actual[38:], target[38:])
        np.testing.assert_allclose(actual[31:33], [.501, -.501])
        np.testing.assert_allclose(actual[33:38], .0013)
        np.testing.assert_array_equal(right_lead(target, target), target)
        sequence = np.stack([previous, target, -target])
        np.testing.assert_array_equal(right_lead(sequence[:-1], sequence[1:])[0], actual)
        with self.assertRaises(ValueError):
            right_lead(target, np.zeros(46))

    def test_net_load_averages_vectors_instead_of_magnitudes(self):
        from coforobo.policies.solver_transfer import net_peak
        trace = np.zeros((45, 3))
        trace[:10, 0] = 15.
        trace[10:20, 0] = -15.
        trace[20:40] = [3., 4., 0.]
        trace[40:, 0] = 120.  # trailing incomplete interval
        self.assertEqual(net_peak(trace), 5.)
        self.assertEqual(net_peak(trace[:20]), 0.)
        self.assertIsNone(net_peak(trace[:19]))
        trace[0] = np.nan
        with self.assertRaises(ValueError):
            net_peak(trace)

    def test_compliant_trial_and_ablation(self):
        audit = check(self.good)
        self.assertGreater(audit['hold_frames'], 75)
        self.assertGreater(audit['peak_relief_mm'], 0.)
        self.assertEqual(limits(self.base)['fork_n']['samples_over'], 42)
        self.assertGreater(compare(self.base, self.good)['peak_reduction_pct'], 20.)
        with self.assertRaisesRegex(ValueError, 'exceeded'):
            check(self.base)
        with self.assertRaisesRegex(ValueError, 'Different perturbation'):
            compare(self.base, dict(self.good, disturbance=[1580, -7, 7]))

    @unittest.skipUnless((NIGHT / 'warp_stream_v1.npz').exists(), 'requires streaming Warp demo')
    def test_applied_disturbance_and_response(self):
        from coforobo.night.warp_series import assess
        path = NIGHT / 'warp_stream_v1.npz'
        job = dict(scene=[.384, .045, 48, .004, -.003], disturbance=[1580., -7.875, 7.875],
                   method='stream_v1')
        result = assess(job, path)
        self.assertTrue(result['success'])
        self.assertGreater(result['metrics']['shift_mm'], 5.)
        self.assertGreater(result['metrics']['delay_ms'], 0.)
        with self.assertRaisesRegex(ValueError, 'reset'):
            assess(dict(job, disturbance=None), path)
        with self.assertRaisesRegex(ValueError, 'controller'):
            assess(dict(job, method='dino'), path)

    @unittest.skipUnless((NIGHT / 'warp_stream_v1.npz').exists(), 'requires streaming Warp demo')
    def test_wrist_comparison_requires_distinct_logged_observer(self):
        from coforobo.night.warp_series import assess, command, name
        path = NIGHT / 'warp_stream_v1.npz'
        job = dict(scene=[.384, .045, 48, .004, -.003], disturbance=[1580., -7.875, 7.875],
                   method='stream_v1', index=0, seed=9741)
        augmented = dict(job, observer=True)
        self.assertEqual(name(job), name(augmented))
        self.assertIn('--wrist-observer', command(augmented, path))
        self.assertNotIn('--wrist-observer', command(job, path))
        with self.assertRaisesRegex(ValueError, 'Wrong wrist controller'):
            assess(augmented, path)

    def test_reconstruction_refuses_different_actions_and_gates(self):
        from coforobo.policies.reconstruct_warp import compare
        reference = dict(actions=np.zeros((20, 45)), stream_active=np.array([False, True]),
                         stream_locked=np.array([False, False]), action_keys=np.array([0, 0]),
                         image_ms=np.array([0, 100]), stream_code=np.zeros((2, 6)))
        same = compare(reference, reference['actions'], reference)
        self.assertTrue(same['exact_actions'])
        changed = reference['actions'].copy()
        changed[9, 0] = .006
        with self.assertRaisesRegex(ValueError, 'action drift'):
            compare(reference, changed, reference)
        with self.assertRaises(AssertionError):
            compare(reference, reference['actions'], dict(reference, stream_active=[False, False]))
        with self.assertRaises(AssertionError):
            compare(reference, reference['actions'], dict(reference, image_ms=[0, 200]))

    def test_alignment_and_telemetry_order(self):
        shifted = np.roll(self.good['qpos_before'], 1, axis=0)
        with self.assertRaisesRegex(ValueError, 'Inconsistent basket'):
            check(dict(self.good, qpos_before=shifted))
        with self.assertRaisesRegex(ValueError, 'alignment tolerance'):
            check(dict(self.good, scene=np.array([.384, .057, 48, .029, -.003])))

    def test_reward_alone_is_insufficient(self):
        for key, i, replacement, expected in (
                ('grip_n', 790, 0., 'three-finger'),
                ('pad_n', 763, 0., 'press'),
                ('fork_n', 800, 0., 'fork support'),
                ('fork_n', 600, 12.01, 'exceeded'),
                ('dose', 800, 1., 'progression'),
                ('relief_mm', 810, 2., 'relief'),
                ('travel', 800, np.nan, 'Invalid')):
            with self.subTest(key=key, i=i):
                trace = self.good[key].copy()
                trace[i] = replacement
                with self.assertRaisesRegex(ValueError, expected):
                    check(dict(self.good, **{key: trace}))
