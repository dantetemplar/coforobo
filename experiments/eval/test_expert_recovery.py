"""Short regression tests for the physical intervention runner."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from coforobo.expert.reference import CTRL
from coforobo.tests.test_expert import _write_synthetic_reference
from experiments.eval.expert_recovery import InterventionCell, InterventionEnv, ProprioBC, branch, errors


class Recovery(unittest.TestCase):
    def test_quaternion_sign_and_both_tools(self):
        q = np.zeros(60)
        q[[-11, -4]] = 1.
        other = q.copy()
        other[[-11, -4]] = -1.
        other[-14], other[-7] = .002, -.003
        other[CTRL[0]] = .008
        self.assertEqual(errors(q, other), dict(joint_mrad=8., tool_mm=3., rotation_deg=0.))

    def test_physical_branch_and_intervention(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'ref.npz'
            _write_synthetic_reference(path, ticks=100)
            env = InterventionEnv(path)
            env.reset()
            zeros = np.zeros(len(CTRL))
            env.step(zeros)
            other = branch(env)
            self.assertIs(other.cell.data, other.data)
            self.assertIsNot(other.model, env.model)
            other.step(zeros)
            self.assertEqual(len(env.cell.trace['ctrl']), 20)
            env.step(zeros)
            np.testing.assert_array_equal(other.data.qpos, env.data.qpos)
            other.cell.powder.h[0] = .01
            self.assertEqual(env.cell.powder.h[0], 0.)
            # Same student and plant state; changing privileged goal data must
            # not affect the PD commands issued during the student window.
            bank = Path(tmp)/'student.npz'
            np.savez(bank, qpos=np.zeros((8, 60)), qvel=np.zeros((8, 58)), ctrl=np.zeros((40, 45)))
            student = ProprioBC([bank])
            other = branch(env)
            assert isinstance(env.cell, InterventionCell) and isinstance(other.cell, InterventionCell)
            env.cell.student = other.cell.student = student
            env.step(zeros)
            other.reference.nominal[40:60, 17] += .02
            other.step(np.ones(len(CTRL)))
            np.testing.assert_array_equal(other.cell.trace['ctrl'][40:], env.cell.trace['ctrl'][40:])
            np.testing.assert_array_equal(other.data.qpos, env.data.qpos)
            self.assertNotEqual(other.cell.prev[17], env.cell.prev[17])
