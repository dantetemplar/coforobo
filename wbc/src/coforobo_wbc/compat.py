"""Compatibility boundary for mjlab / wbc-mjlab runtime internals.

wbc-mjlab is a young (0.0.x) add-on over mjlab. Private or semi-private touches
(manager term access, mutable simulator buffers, and the one MotionCommand
subclass hook) live here so an upstream bump only requires auditing this file.
"""
from __future__ import annotations

import torch

MOTION = "motion"
JOINT_ACTION = "joint_pos"
DOSE_REWARD = "coffee_contact"
GRINDER_BODY = "station/grinder"


def motion_command(env):
    return env.command_manager.get_term(MOTION)


def motion_time_steps(command):
    return command.time_steps


def tracked_joint_pos(command):
    return command.tracked_joint_pos


def trajectory_ids(command):
    return command.trajectory_ids


def motion_segment_names(command):
    return command.motion.segment_names


def clip_end(command):
    return command.motion.segment_end_idx[command.trajectory_ids]


def clip_finished(env):
    command = motion_command(env)
    return motion_time_steps(command) + 1 >= clip_end(command)


def reward_term(env, name=DOSE_REWARD):
    return env.reward_manager.get_term_cfg(name).func


def action_term(env, name=JOINT_ACTION):
    return env.action_manager.get_term(name)


def action_target_names(env, name=JOINT_ACTION):
    return action_term(env, name).target_names


def action_dim(env):
    return env.action_manager.total_action_dim


def action_scale(env, name=JOINT_ACTION):
    return env.cfg.actions[name].scale


def sim_model(env):
    return env.sim.mj_model


def sim_qpos(env):
    return env.sim.data.qpos


def step_dt(env):
    return env.step_dt


def _command_env(command):
    return command._env


def _grinder_body(env):
    return env.sim.mj_model.body(GRINDER_BODY)


def _body_positions(env):
    return env.sim.model.body_pos


_ALIGNED_MOTION = None


def _aligned_motion_class():
    """Build the subclass lazily so importing compat never starts mjlab setup."""
    global _ALIGNED_MOTION
    if _ALIGNED_MOTION is None:
        from wbc_mjlab.env.mdp.commands import MotionCommand

        class GrinderAlignedMotion(MotionCommand):
            """MotionCommand paired with a moving physical grinder per demo clip.

            The upstream resample hook is private; keep the subclass here next
            to the other compatibility code and use only the helpers above.
            """

            def __init__(self, cfg, env):
                super().__init__(cfg, env)
                from .library import offset

                body = _grinder_body(env)
                self.grinder = body.id
                self.locations = torch.tensor([offset(n) for n in motion_segment_names(self)],
                                              device=env.device, dtype=torch.float32)
                self.locations += torch.as_tensor(body.pos[:2].copy(), device=env.device)

            def _resample_command(self, env_ids):
                super()._resample_command(env_ids)
                # Pair the physical grinder with the sampled demonstration,
                # including in partial resets. Never shift the mat, button
                # travel or robot origin.
                positions = _body_positions(_command_env(self))
                positions[env_ids, self.grinder, :2] = self.locations[trajectory_ids(self)[env_ids]]

        _ALIGNED_MOTION = GrinderAlignedMotion
    return _ALIGNED_MOTION


def make_grinder_aligned_motion(cfg, env):
    return _aligned_motion_class()(cfg, env)
