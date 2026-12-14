"""Behavioral and isolation checks for the learned H2 controller."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from coforobo.policies.motor_policy import MotorPolicy
from coforobo.world.pickup_bc import scenes
from coforobo.world.robot import OUT, ROBOT
from coforobo.policies.run_policy import evaluate
from coforobo.perception.stereo_model import CENTER, SCALE, StereoNet

READY = ROBOT == 'h2' and all((OUT / name).exists() for name in (
    'policy/motor_bc.npz', 'vision/stereo_net.npz', 'policy_referee.npz', 'pickup.xml'))


@unittest.skipUnless(READY, 'run make policy-train')
class PolicyTests(unittest.TestCase):
    def test_context_controls_both_arms(self):
        actor = MotorPolicy(OUT / 'policy/motor_bc.npz')

        def targets(state):
            actor.progress = actor.scan
            actor.seen = False
            encoders = actor.motor(actor.scan) + actor.feedback(actor.scan)
            actor.act(encoders, state)
            return actor.motor([5000., 15400.])

        a = targets(np.zeros(5))
        tool = targets(np.array([.7, -.5, .6, 0., 0.]))
        station = targets(np.array([0., 0., 0., -.6, .7]))
        self.assertGreater(np.linalg.norm((tool-a)[0, 17:24]), .02)
        self.assertGreater(np.linalg.norm((station-a)[1, 31:38]), .005)
        self.assertLess(np.linalg.norm((tool-a)[1, 31:38]), .001)

    def test_feedback_and_refusal(self):
        def advance(delta):
            actor = MotorPolicy(OUT / 'policy/motor_bc.npz')
            actor.progress = 600.
            q = actor.motor(600.) + actor.feedback(600.)
            q[15] += delta
            actor.act(q)
            return actor.progress

        self.assertLess(advance(-.010), advance(0.))
        with self.assertRaisesRegex(ValueError, 'encoder envelope'):
            advance(.15)

    def test_no_training_overlap(self):
        train = {tuple(x) for x in np.vstack((scenes(1792, 812), scenes(96, 291)))}
        self.assertTrue(all(tuple(x) not in train for x in scenes(8, 1517)))

    @unittest.skipUnless((OUT / 'policy/policy.npz').exists(), 'run make policy first')
    def test_recorded_pixels_are_sufficient(self):
        with np.load(OUT / 'policy/policy.npz') as data:
            net = StereoNet(OUT / 'vision/stereo_net.npz')
            rgb = data['rgb']
            np.testing.assert_allclose(CENTER + net(rgb) * SCALE, data['estimate'], atol=1e-5)
            for broken in (rgb[::-1], np.stack([rgb[0]]*2), np.zeros_like(rgb)):
                with self.assertRaises(ValueError):
                    net(broken)

    @unittest.skipUnless(os.environ.get('MUJOCO_GL') == 'egl', 'requires EGL')
    def test_no_teacher_or_success_fallback(self):
        scene = np.array([.384, .057, 48, .004, -.003])
        with (patch('coforobo.world.pickup_motion.ik', side_effect=AssertionError('IK called')),
              patch('coforobo.perception.head_camera.estimate', side_effect=AssertionError('old detector called')),
              patch('coforobo.world.pickup.PickupCycle.move', side_effect=AssertionError('script called'))):
            for fault, reason in [('blind', 'Missing stereo input'), ('blocked', 'encoder envelope')]:
                result = evaluate((scene, False, fault))
                self.assertIn(reason, result['failure'])
            pixels = []
            predict = StereoNet.__call__

            def remember(net, rgb):
                pixels.append(rgb.copy())
                return predict(net, rgb)

            with patch.object(StereoNet, '__call__', remember):
                result = evaluate((scene, False, None))
            self.assertNotIn('failure', result)
            self.assertEqual(result['dose'], 1.)
            self.assertGreater(result['lift_mm'], 110.)
            self.assertLess(result['hold_spread_mm'], 6.)
            self.assertEqual(len(pixels), 1)
            # Keep the original frame, change the physical scene. With stale
            # vision the actor must not silently recover via simulator truth.
            with patch.object(StereoNet, '__call__', lambda net, _: predict(net, pixels[0])):
                for stale in ([.37, .04, 41., -.004, .003], [.384, .057, 48., -.005, .004]):
                    result = evaluate((np.array(stale), False, None))
                    self.assertIn('failure', result)
