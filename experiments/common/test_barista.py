"""Synthetic referee/score checks. No simulator rollout or model updates."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from experiments.common.barista import assess, contact_diagnostics, run_warp
from experiments.ppo.progress import paired
from experiments.ppo.rollout import rewards

SCENE = [.38, .05, 45., .003, -.001]


def trace(peak=10.):
    n = 1400
    q = np.zeros((n, 60))
    q[:, 56] = 1.
    q[0, 53:56] = [*SCENE[:2], 1.065]
    xyz = np.tile([.38, .05, 1.065], (n, 1))
    xyz[310:, 2] += .12
    xyz[500:950] = [.419, .264, 1.19]
    q[1:, 53:56] = xyz[:-1]
    grip = np.zeros((n, 3))
    grip[250:] = 4.
    fork = np.zeros(n)
    fork[500:950] = 4.
    fork[500] = peak
    travel = np.zeros(n)
    travel[740:750] = .006
    q[1:, 52] = travel[:-1]
    return dict(qpos_before=q, dt=.02, basket_xyz=xyz, actions=np.zeros((n, 45)), grip_n=grip,
                fork_n=fork, travel=travel, pad_n=travel*300., dose=np.clip((np.arange(n)-742)/175, 0, 1),
                picked=True, hold_frames=200, action_jump_rad=np.zeros(280), stream_active=np.zeros(280, bool),
                relief_mm=np.zeros(n), max_relief_mm=1.4, grinder_xy=SCENE[3:])


class Barista(unittest.TestCase):
    def test_no_discontinuity_near_legacy_limit(self):
        returns = []
        for peak in (11.9, 12., 12.1):
            log = trace(peak)
            row = assess(log, SCENE, None)
            self.assertTrue(row['task_success'])
            self.assertFalse(row['contact']['review'])
            returns.append(rewards(log, None, 280, True).sum())
        self.assertTrue(np.all(np.diff(returns) < 0))
        self.assertLess(returns[0]-returns[-1], .01)

    def test_review_is_distinct_from_task_and_cost(self):
        log = trace(223.85)
        row = assess(log, SCENE, None)
        self.assertTrue(row['contact']['review'])
        self.assertEqual(row['contact']['first_alert_ms'], 10020)
        self.assertLess(rewards(log, None, 280, True).sum(), 0)
        log['grip_n'][501] = 0.
        self.assertFalse(assess(log, SCENE, None)['task_success'])

    def test_short_native_shock_does_not_disappear_in_mean(self):
        vectors = np.zeros((40, 2, 3))
        vectors[21, 0, 0] = 50.
        d = contact_diagnostics(dict(dose=np.zeros(40), fork_n=np.zeros(40)), vectors)
        self.assertEqual(d['peak_20ms_N'], 2.5)
        self.assertEqual(d['first_alert_ms'], 22)
        self.assertEqual(d['peak_1ms_N'], 50.)

    def test_failures_despite_normal_fork_load(self):
        for key, i, value in [('grip_n', 320, 0.), ('fork_n', 805, 0.), ('pad_n', 742, 0.),
                              ('pad_n', 747, 7.), ('dose', 850, 0.), ('dose', -1, .99),
                              ('grip_n', -2, 0.), ('action_jump_rad', 20, .04)]:
            with self.subTest(key=key, i=i):
                log = trace()
                log[key][i] = value
                self.assertFalse(assess(log, SCENE, None)['task_success'])
        for i in (780, 1100):
            log = trace()
            log['qpos_before'][i, 56:58] = [np.cos(.1), np.sin(.1)]
            self.assertFalse(assess(log, SCENE, None)['task_success'])
        for i in (800, 1390):
            log = trace()
            log['basket_xyz'][i, 0] += .02
            log['qpos_before'][i+1, 53] += .02
            self.assertFalse(assess(log, SCENE, None)['task_success'])
        log = trace()
        log['interrupted'] = True
        self.assertFalse(assess(log, SCENE, None)['task_success'])

    def test_legacy_runner_rechecks_button_and_rejects_io_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, bad in enumerate((True, False)):
                def run(*args, output, **kwargs):
                    log = trace(12.1)
                    if bad:
                        log['pad_n'][743] = 7.
                    np.savez(output, **log)
                    raise RuntimeError('Exceeded force or travel limit')
                _, row = run_warp(run, None, None, None, SCENE, None, Path(tmp)/f'{i}.npz')
                self.assertEqual(row['task_success'], not bad)
            with self.assertRaises(RuntimeError):
                run_warp(lambda *a, **k: self.fail_io(), None, None, None, SCENE, None, Path(tmp)/'error.npz')

    @staticmethod
    def fail_io():
        raise RuntimeError('bad renderer')

    def test_paired_reset_and_reaction(self):
        rows = []
        for suite in ('push', 'stationary'):
            impulse = [1400, 7., 4.] if suite == 'push' else None
            rows.append(dict(seed=151007, suite=suite, scene=SCENE.copy(), push=impulse,
                             task_success=True, adaptation={'reaction_ms': 160} if impulse else {}))
        self.assertEqual(paired(rows)['median_reaction_ms'], 160)
        self.assertEqual(paired(rows)['both_completed'], 1)
        rows[0]['scene'][3] += .001
        with self.assertRaises(ValueError):
            paired(rows)
        with self.assertRaises(ValueError):
            paired(rows[:1])
