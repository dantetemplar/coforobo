"""Checks for paired equipment motion, causal visual updates and decoder blending."""
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np

from coforobo.perception.dino_chunks import expand
from experiments.feedback.grasp import ConfirmGrip, HandFault
from experiments.feedback.moving import Translation
from experiments.feedback.refresh import StationVision
from experiments.common.replay_sensors import scene


class MovingStation(unittest.TestCase):
    def test_grasp_requires_sustained_opposing_contacts(self):
        from coforobo.world.grind import CycleError
        gate = ConfirmGrip()
        target = np.zeros(45)
        self.assertFalse(gate.wait(target))
        target[25] = .13
        for _ in range(50):
            gate.observe(np.r_[np.ones(14), np.zeros(19)])
        self.assertTrue(gate.wait(target))
        for _ in range(39):
            gate.observe(np.ones(33))
        self.assertTrue(gate.wait(target))
        gate.observe(np.ones(33))
        self.assertFalse(gate.wait(target))
        for _ in range(20):
            gate.observe(np.zeros(33))
        with self.assertRaises(CycleError):
            gate.wait(target)
        stuck = ConfirmGrip()
        for _ in range(10):
            self.assertTrue(stuck.wait(target))
        with self.assertRaises(CycleError):
            stuck.wait(target)

    def test_fault_is_plant_side_left_fingers_only(self):
        fault = HandFault(1, 3)
        fault.apply(0, np.zeros(45))
        requested = np.ones(45)
        for i in [1, 2, 3]:
            actual = fault.apply(i, requested)
            np.testing.assert_array_equal(actual[:24], np.ones(24))
            np.testing.assert_array_equal(actual[31:], np.ones(14))
            np.testing.assert_allclose(actual[24:31], .0006 if i == 3 else 0.)
        np.testing.assert_array_equal(requested, np.ones(45))

    def test_slide_rigid_and_independent(self):
        model = scene(moving=True)
        self.assertEqual((model.nmocap, model.neq, model.nq), (1, 0, 60))
        data = mj.MjData(model)
        origin = data.mocap_pos[0, :2].copy()
        rows = []
        path = Translation(-1, True).path([.38, .05, 44., 0., .002])
        for p in (path[0], path[-1]):
            data.mocap_pos[0, :2] = origin+p
            mj.mj_forward(model, data)
            rows.append(np.stack([data.site('dose_target').xpos, data.geom('fork').xpos,
                                  data.geom('cap').xpos, data.body('basket').xpos, data.geom('mat').xpos]))
        np.testing.assert_allclose(rows[1]-rows[0], [[-.01, 0., 0.]]*3+[[0.]*3]*2, atol=1e-12)
        self.assertLess(np.abs(np.diff(path, axis=0)).max(), .000032)
        self.assertEqual(model.body('basket').mass.item(), .38)
        control = Translation(-1, False).path([.38, .05, 44., 0., .002])
        np.testing.assert_array_equal(control[:5251], path[:5251])
        self.assertTrue((control == path[0]).all())

    def test_live_crop_and_fixed_context(self):
        ref = np.zeros((2, 144, 176, 3), np.uint8)
        new = np.full_like(ref, 40)
        new[1] = 100
        mix = StationVision.composite(ref, new)
        np.testing.assert_array_equal(mix[:, :72, :80], new[:, :72, :80])
        self.assertFalse(mix[:, 72:].any() or mix[:, :, 80:].any() or ref.any())

    def test_abstain_confirm_and_preserve_pickup(self):
        policy = StationVision()
        policy.original = np.zeros(2)
        for code, novelty in [([0., .4], .3), ([2., 1.], .6), ([2., 1.], 2.), ([-2., 1.], .5),
                              ([1., 0.], .7), ([np.nan, 0.], .4), ([1., 0.], .4)]:
            policy.confirm(np.array(code), novelty)
            self.assertIsNone(policy.accepted)
        policy.confirm(np.array([1.2, 0.]), .4)
        np.testing.assert_allclose(policy.accepted, [1.1, 0.])
        code = np.array([.5, .2, .4, .3, 0., 0.])
        rng = np.random.default_rng(42)
        coeff = np.repeat(rng.normal(size=(len(expand(code)), 1, 45)), 121, axis=1)
        actor = SimpleNamespace(offset=100, committed=True, target_code=code.copy(), coefficients=coeff)
        original = np.tile(expand(code) @ coeff[:, 0], (100, 1))
        for i in range(7):
            result = policy.adjust(actor, None, np.zeros(45), original)
            if i == 0:
                np.testing.assert_array_equal(result[0], original[0])
            actor.offset += 100
        np.testing.assert_allclose(result[-1], expand(np.r_[code[:4], 1.1, 0.]) @ coeff[:, 0])
        np.testing.assert_array_equal(actor.target_code, code)
