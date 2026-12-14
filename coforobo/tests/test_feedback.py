"""Checks for observation timing, policy isolation and unassisted contact dynamics."""
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from coforobo.perception.eye_feedback import Feedback
from coforobo.policies.motor_policy import MotorPolicy
from coforobo.world.pickup import SCENE
from coforobo.world.pickup_bc import place
from coforobo.world.robot import OUT, ROBOT
from coforobo.policies.run_feedback import cases
from coforobo.perception.stereo_model import CENTER, SCALE


@unittest.skipUnless(ROBOT == 'h2' and (OUT / 'feedback/feedback.npz').exists(), 'run make feedback-train')
class TrackingTests(unittest.TestCase):
    def test_paired_scenes(self):
        jobs = list(cases(9, 5927))
        self.assertEqual(len(jobs), 27)
        for i in range(0, len(jobs), 3):
            group = jobs[i:i+3]
            self.assertEqual([j[3] for j in group], ['frozen', 'direct', 'ppo'])
            for j in group[1:]:
                np.testing.assert_array_equal(j[1], group[0][1])
                np.testing.assert_array_equal(j[2], group[0][2])

    @unittest.skipUnless((OUT / 'feedback/feedback_run.npz').exists(), 'run make feedback')
    def test_gate_preserves_first_scan_when_unchanged(self):
        with np.load(OUT / 'feedback/feedback_run.npz') as log:
            first = log['crops'][0]
            initial = (log['estimate']-CENTER)/SCALE
        policy = MotorPolicy(OUT / 'policy/motor_bc.npz')
        feedback = Feedback(OUT / 'feedback/feedback.npz', gated=True)
        with patch('coforobo.perception.eye_feedback.patch', return_value=first):
            for i in range(101):
                feedback.update(policy, None, initial if i == 0 else None)
        self.assertFalse(feedback.active)
        np.testing.assert_array_equal(feedback.target, initial)
        self.assertFalse(policy.transitions)

    def test_correction_is_continuous(self):
        policy = MotorPolicy(OUT / 'policy/motor_bc.npz')
        policy.progress = policy.scan
        initial = policy.motor(policy.scan) + policy.feedback(policy.scan)
        policy.act(initial, np.zeros(5))
        for t, delta in [(1960., .4), (2060., -.4)]:
            policy.progress = t
            before = [policy.reference(t, k) for k in (0, 1)]
            policy.retarget(np.array([delta, .1, 0., 0., 0.]))
            for k in (0, 1):
                np.testing.assert_allclose(before[k], policy.reference(t, k), atol=1e-10)
        np.testing.assert_allclose(policy.reference(2660.), policy.motor(2660.))
        self.assertRaises(ValueError, policy.retarget, np.full(5, np.nan))

    @unittest.skipUnless((OUT / 'feedback/feedback_run.npz').exists(), 'run make feedback')
    def test_reconstruct_updates_from_stereo_alone(self):
        with np.load(OUT / 'feedback/feedback_run.npz') as log:
            crops, times = log['crops'], log['tracking_ms']
            expected = log['predictions']
            initial = (log['estimate']-CENTER)/SCALE
            gated = 'mode' in log and log['mode'].item() == 'gated'
        self.assertEqual(crops.shape, (21, 2, 32, 32))
        policy = MotorPolicy(OUT / 'policy/motor_bc.npz')
        feedback = Feedback(OUT / 'feedback/feedback.npz', gated=gated)
        with patch('coforobo.perception.eye_feedback.patch', side_effect=list(crops)):
            for i in range(101):
                policy.progress = times[i//5]
                self.assertEqual(feedback.needs_image, i % 5 == 0)
                feedback.update(policy, None, initial if i == 0 else None)
                policy.seen = True
        self.assertFalse(feedback.needs_image)
        computed = np.stack([r[2] for r in feedback.log]) * SCALE + CENTER
        np.testing.assert_allclose(computed, expected, atol=1e-6)
        np.testing.assert_allclose(computed[:, 2:], np.tile(expected[0, 2:], (21, 1)))

    @unittest.skipUnless((OUT / 'feedback/feedback_run.npz').exists(), 'run make feedback')
    def test_physical_replay(self):
        # Reproduce the first 6.7 s with only the initial conditions, motor
        # commands and finite disturbance. No edits to the moving holder.
        with np.load(OUT / 'feedback/feedback_run.npz') as log:
            pose, force = log['truth'], log['push']
            qpos, ctrl = log['qpos'], log['ctrl']
            self.assertEqual(log['dose'][-1], 1.)
            self.assertTrue(log['steady'][-1500:].all())
        model = mj.MjModel.from_xml_path(str(SCENE))
        place(model, pose[:3])
        model.body('grinder').pos[:2] += pose[3:]
        d = mj.MjData(model)
        d.qpos[7:52] = qpos[0, 7:52]
        body = model.body('basket').id
        worst = 0.
        for i, command in enumerate(ctrl[:6700]):
            worst = max(worst, abs(d.qpos-qpos[i]).max())
            d.ctrl[:] = command
            d.xfrc_applied[body, :2] = force[1:] if 0 <= i-force[0] < 25 else 0.
            mj.mj_step(model, d)
        self.assertLess(worst, 1e-6)
        self.assertGreater(d.qpos[55] - qpos[0, 55], .11)
