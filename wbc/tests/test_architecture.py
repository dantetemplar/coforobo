"""Architecture guards: pinned upstream, no vendoring, private API isolated."""
import tomllib
import unittest
from types import SimpleNamespace

import torch
from coforobo_wbc import PROJECT, compat

SOURCE = PROJECT / "src" / "coforobo_wbc"

FORBIDDEN = (
    "env.command_manager",
    "env.reward_manager",
    "env.action_manager",
    "env.termination_manager",
    "env.observation_manager",
    "env.sim.",
    "self._env",
    "._resample_command",
    "command.time_steps",
    "command.tracked_joint_pos",
    "command.trajectory_ids",
    "command.motion.",
    "segment_end_idx",
    "segment_names",
)


class UpstreamPolicy(unittest.TestCase):
    def test_versions_are_pinned(self):
        data = tomllib.loads((PROJECT / "pyproject.toml").read_text())
        deps = set(data["project"]["dependencies"])
        self.assertIn("mjlab==1.6.1", deps)
        self.assertIn("wbc-mjlab==0.0.6", deps)
        self.assertIn("warp-lang==1.20.1", deps)
        self.assertIn("mujoco-warp==4.1.0", deps)

    def test_upstream_is_not_vendored(self):
        self.assertFalse((SOURCE / "wbc_mjlab").exists())
        self.assertFalse((SOURCE / "mjlab").exists())
        self.assertFalse((PROJECT / "src" / "wbc_mjlab").exists())
        self.assertFalse((PROJECT / "src" / "mjlab").exists())

    def test_private_upstream_access_is_isolated(self):
        offenders = {}
        for path in sorted(SOURCE.glob("*.py")):
            if path.name == "compat.py":
                continue
            hits = [token for token in FORBIDDEN if token in path.read_text()]
            if hits:
                offenders[path.name] = hits
        self.assertEqual(offenders, {})


class Adapter(unittest.TestCase):
    def test_manager_and_sim_accessors(self):
        command = SimpleNamespace(
            time_steps=torch.tensor([4, 2]),
            trajectory_ids=torch.tensor([0, 1]),
            motion=SimpleNamespace(segment_end_idx=torch.tensor([5, 9])),
            tracked_joint_pos=torch.zeros(2, 45),
        )
        action = SimpleNamespace(target_names=("a", "b"))
        def reward(env):
            return None

        env = SimpleNamespace(
            command_manager=SimpleNamespace(get_term=lambda name: command),
            reward_manager=SimpleNamespace(get_term_cfg=lambda name: SimpleNamespace(func=reward)),
            action_manager=SimpleNamespace(get_term=lambda name: action, total_action_dim=45),
            cfg=SimpleNamespace(actions={"joint_pos": SimpleNamespace(scale=.25)}),
            sim=SimpleNamespace(mj_model="mj", model="warp", data=SimpleNamespace(qpos="qpos")),
            step_dt=.02,
        )
        self.assertIs(compat.motion_command(env), command)
        self.assertEqual(compat.clip_finished(env).tolist(), [True, False])
        self.assertIs(compat.reward_term(env), reward)
        self.assertEqual(compat.action_target_names(env), ("a", "b"))
        self.assertEqual(compat.action_dim(env), 45)
        self.assertEqual(compat.action_scale(env), .25)
        self.assertEqual(compat.sim_model(env), "mj")
        self.assertEqual(compat.sim_qpos(env), "qpos")
        self.assertEqual(compat.step_dt(env), .02)
        self.assertIs(compat.tracked_joint_pos(command), command.tracked_joint_pos)


if __name__ == "__main__":
    unittest.main()
