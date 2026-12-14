"""Independent checks of the free tool, finger contacts and recorded controls."""
import copy
import unittest

import mujoco as mj
import numpy as np

from coforobo.world.pickup import PickupCycle, ROLLOUT, SCENE
from coforobo.world.pickup_motion import FINGERS, pickup_plan
from coforobo.world.robot import ROBOT
from coforobo.world.grind import CycleError


@unittest.skipUnless(ROBOT == "h2" and ROLLOUT.is_file(), "run make pickup first")
class PickupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mj.MjModel.from_xml_path(str(SCENE))
        with np.load(ROLLOUT) as archive:
            cls.log = dict(archive)

    def test_unattached_and_initially_supported(self):
        m, log = self.model, self.log
        self.assertEqual(m.body("basket").parentid.item(), 0)
        self.assertEqual(m.joint("portafilter").type.item(), mj.mjtJoint.mjJNT_FREE)
        self.assertEqual(m.neq, 0)
        self.assertNotIn(m.joint("portafilter").id, m.actuator_trnid[:, 0])
        self.assertAlmostEqual(m.body("basket").mass.item(), .38)
        before = log["phase"] == "approach"
        self.assertEqual(log["grip_n"][before].max(), 0.)
        self.assertAlmostEqual(log["mat_n"][before][-100:].mean(), .38 * 9.81, delta=.05)
        self.assertLess(np.ptp(log["basket_xyz"][before], axis=0).max(), .0005)

    def test_controls_alone_reproduce_the_pickup(self):
        m, log = self.model, self.log
        d = mj.MjData(m)
        # Only initialize the robot's driven joints. The holder starts at qpos0.
        joints = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        d.qpos[joints] = log["qpos"][0, joints]
        worst = 0.
        for pose, control in zip(log["qpos"], log["ctrl"], strict=True):
            worst = max(worst, np.max(np.abs(d.qpos - pose)))
            d.ctrl[:] = control
            mj.mj_step(m, d)
        self.assertLess(worst, 1e-6)
        self.assertFalse(d.warning.number.any())
        lo, hi = m.jnt_range[m.actuator_trnid[:, 0]].T
        q = log["qpos"][:, joints]
        self.assertTrue(((q >= lo - .0001) & (q <= hi + .0001)).all())

    def test_open_hand_cannot_lift(self):
        m, log = self.model, self.log
        d = mj.MjData(m)
        d.qpos[:] = log["qpos"][0]
        fingers = [m.actuator(f"left_hand_{n}_joint").id for n in FINGERS]
        wrist, tool = [], []
        for control in log["ctrl"][:np.flatnonzero(log["phase"] == "insert")[0]]:
            d.ctrl[:] = control
            d.ctrl[fingers] = log["ctrl"][0, fingers]
            mj.mj_step(m, d)
            wrist.append(d.body("left_hand_mount").xpos[2])
            tool.append(d.body("basket").xpos[2])
        self.assertGreater(wrist[-1] - min(wrist), .11)
        self.assertLess(np.ptp(tool), .001)

    def test_missed_grip_blocks_pickup(self):
        model = self.model
        paths = pickup_plan(model)
        # Motor targets stay open in both closing phases.
        paths["close"] = paths["grasp"] = lambda _: paths["approach"](1.)
        cycle = PickupCycle(model, paths)
        with self.assertRaisesRegex(CycleError, "Timeout waiting for grasp"):
            cycle.run()
        self.assertNotIn("pickup", cycle.trace["phase"])
        self.assertEqual(cycle.dose, 0.)

    def test_replan_from_shifted_holder(self):
        # Change only the free tool's initial pose. No change to mat, grinder
        # or hand targets: the planner has to measure the new grip point.
        for dx, dy, yaw in [(-8, 6, -3), (8, 6, 3), (10, -4, -2)]:
            with self.subTest(x_mm=dx, y_mm=dy, yaw_deg=yaw):
                model = copy.copy(self.model)
                start = model.joint("portafilter").qposadr.item()
                model.qpos0[start:start+2] += np.array([dx, dy]) / 1000
                half = np.deg2rad(yaw) / 2
                model.qpos0[start+3:start+7] = [np.cos(half), 0, 0, np.sin(half)]
                cycle = PickupCycle(model, pickup_plan(model))
                cycle.move("approach", 1.45)
                cycle.move("close", .55)
                cycle.move("grasp", .40, dwell=.08)
                cycle.move("pickup", 1.45, dwell=.10)
                self.assertGreater(cycle.trace["basket_xyz"][-1][2] - cycle.floor_z, .11)
                self.assertEqual(cycle.trace["mat_n"][-1], 0.)
                self.assertGreater(min(cycle.trace["grip_n"][-1]), .5)

    def test_full_cycle(self):
        log = self.log
        phases = log["phase"]
        raised = phases == "insert"
        self.assertTrue((log["grip_n"][raised] > .5).all())
        self.assertEqual(log["mat_n"][raised].max(), 0.)
        self.assertGreater(log["basket_xyz"][raised, 2].min() - log["basket_xyz"][0, 2], .11)
        self.assertEqual(log["dose"][-1], 1.)
        self.assertLess(log["fork_n"].max(), 12.)
        pressing = (log["travel"] >= .004) & (log["pad_n"] > .2) & (log["fork_n"] > .25)
        self.assertGreaterEqual(pressing.sum() * float(log["dt"]), .08)
        self.assertTrue(log["steady"][-1500:].all())
        self.assertLess(np.ptp(log["basket_xyz"][-1500:], axis=0).max(), .001)
        self.assertTrue((log["grip_n"][-1500:] > .5).all())
        self.assertEqual(log["fork_n"][-1], 0.)
