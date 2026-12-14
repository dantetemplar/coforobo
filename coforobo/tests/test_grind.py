"""Exercise the two-arm controller and an independent motor-only replay."""
import copy
import unittest

import mujoco as mj
import numpy as np

from coforobo.world.cycle_scene import build
from coforobo.world.grind import Cycle, CycleError, forces
from coforobo.world.motion import plan
from coforobo.world.robot import ROBOT


class GrindTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build()
        cls.paths = plan(cls.model)

    @unittest.skipUnless(ROBOT == "h2", "H2-specific model checks")
    def test_h2_assembly(self):
        model = self.model
        self.assertAlmostEqual(model.opt.timestep, .001)
        self.assertEqual(model.nu, 28)
        for side in ("left", "right"):
            wrist = model.body(f"{side}_wrist_yaw_link")
            hand = model.body(f"{side}_hand_mount")
            self.assertEqual(model.body_parentid[hand.id], wrist.id)
            np.testing.assert_allclose(model.joint(f"{side}_wrist_pitch_joint").range, [-.576, .576])
            np.testing.assert_allclose(model.actuator(f"{side}_shoulder_pitch_joint").forcerange, [-130, 130])

    def test_motor_replay(self):
        model = self.model
        dt = model.opt.timestep
        log = Cycle(model, self.paths).run()
        data = mj.MjData(model)
        data.qpos[:] = log["qpos"][0]
        # Feed controls to a fresh simulation; no pose updates or scripted contacts.
        positions, loads = [], []
        for control in log["ctrl"]:
            positions.append(data.qpos.copy())
            data.ctrl[:] = control
            mj.mj_step(model, data)
            loads.append(forces(model, data))
        np.testing.assert_allclose(positions, log["qpos"], atol=1e-6)
        np.testing.assert_allclose(loads, np.column_stack((log["fork_n"], log["pad_n"])), atol=1e-4)
        self.assertFalse(data.warning.number.any())
        if ROBOT == "h2":
            joints = model.actuator_trnid[:, 0]
            lo, hi = model.jnt_range[joints].T
            angles = log["qpos"][:, model.jnt_qposadr[joints]]
            self.assertTrue(((angles >= lo) & (angles <= hi)).all())

        start = np.flatnonzero(log["dose"] > 0)[0]
        done = np.flatnonzero(log["dose"] == 1)[0]
        stroke = slice(start - round(.08 / dt) + 1, start + 1)
        self.assertTrue(np.all(log["travel"][stroke] >= .004))
        self.assertTrue(np.all(log["pad_n"][stroke] > .2))
        self.assertTrue(np.all(log["fork_n"][stroke.start:done+1] > .25))
        self.assertAlmostEqual((done - start) * dt, 3.5, delta=.01)
        self.assertEqual(log["phase"][start], "push")
        self.assertTrue(np.all(log["travel"][done:] < .0005))
        self.assertEqual(log["fork_n"][-1], 0.)
        hold = log["basket_xyz"][-round(1.5 / dt):]
        self.assertLess(np.ptp(hold, axis=0).max(), .001)
        np.testing.assert_allclose(hold[-1, :2], data.geom("mat").xpos[:2], atol=.015)
        self.assertTrue(np.all(log["steady"][-len(hold):]))

    def test_no_button_contact_no_dose(self):
        model = copy.copy(self.model)
        cap = model.geom("cap")
        cap.contype = cap.conaffinity = 0
        cycle = Cycle(model, self.paths)
        with self.assertRaisesRegex(CycleError, "Timeout waiting for push"):
            cycle.run()
        self.assertEqual(cycle.dose, 0.)
        self.assertFalse(cycle.latched)

    def test_no_support_no_reach(self):
        model = copy.copy(self.model)
        fork = model.geom("fork")
        fork.contype = fork.conaffinity = 0
        cycle = Cycle(model, self.paths)
        with self.assertRaisesRegex(CycleError, "Timeout waiting for seat"):
            cycle.run()
        self.assertNotIn("reach", cycle.trace["phase"])
        self.assertEqual(cycle.dose, 0.)

    def test_payload_and_spring_variations(self):
        for mass, stiffness in [(.28, 150.), (.50, 290.)]:
            with self.subTest(mass=mass, stiffness=stiffness):
                model = copy.copy(self.model)
                basket = model.body("basket")
                basket.inertia[:] *= mass / basket.mass.item()
                basket.mass[:] = mass
                model.joint("travel").stiffness[:] = stiffness
                mj.mj_setConst(model, mj.MjData(model))
                log = Cycle(model, self.paths).run()
                self.assertEqual(log["dose"][-1], 1.)
                self.assertTrue(log["steady"][-1])
