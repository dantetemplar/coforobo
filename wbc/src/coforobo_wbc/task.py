"""Per-environment dosing logic. All inputs are simulator measurements."""
import torch

from . import FPS


def load(env, name):
    # The loose tool can chatter against the fork. Use the actual impulse over
    # the whole control interval instead of sampling only its last millisecond.
    data = env.scene[name].data
    history = getattr(data, "force_history", None)
    force = data.force if history is None else history.mean(dim=2)
    return force[:, 0].norm(dim=-1)


def readings(env):
    travel = env.scene["station"].data.joint_pos[:, 0]
    return travel, load(env, "fork_load"), load(env, "pad_load")


def grip_loads(env):
    return torch.stack([load(env, name) for name in ("thumb_load", "middle_load", "index_load")], dim=-1)


def coffee_state(env):
    travel, fork, pad = readings(env)
    return torch.stack((travel / .008, fork / 6, pad / 2), dim=-1).clamp(0, 3)


def end_of_clip(env):
    # Reset the station and dosing state too, not only WBC's motion cursor.
    cmd = env.command_manager.get_term("motion")
    return cmd.time_steps + 1 >= cmd.motion.segment_end_idx[cmd.trajectory_ids]


class DoseCycle:
    """Debounce simultaneous pad contact, button travel and fork support at 50 Hz."""
    def __init__(self, cfg, env):
        self.carrier = "holder" if "basket" not in env.scene["robot"].body_names else "robot"
        self.basket = env.scene[self.carrier].body_names.index("basket")
        self.chute = env.scene["station"].site_names.index("dose_target")
        self.mat = env.scene["station"].geom_names.index("mat")
        self.press = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.fill = torch.zeros_like(self.press)
        self.hold = torch.zeros_like(self.press)
        self.picked = torch.zeros_like(self.press, dtype=torch.bool)
        self.duration = round(3.5 * FPS)

    def reset(self, env_ids):
        self.press[env_ids] = self.fill[env_ids] = self.hold[env_ids] = 0
        self.picked[env_ids] = False

    def __call__(self, env):
        travel, fork, pad = readings(env)
        carrier, station = env.scene[self.carrier].data, env.scene["station"].data
        xyz = carrier.body_link_pos_w[:, self.basket]
        quat = carrier.body_link_quat_w[:, self.basket]
        level = 1 - 2 * quat[:, 1:3].square().sum(-1) > .99863  # within 3 degrees
        aligned = (xyz - station.site_pos_w[:, self.chute]).norm(dim=-1) < .006
        grasp = torch.ones_like(level)
        if self.carrier == "holder":
            grasp = grip_loads(env).amin(dim=1) > .5
            on_mat = env.scene["mat_load"].data.found[:, 0] > 0
            height = xyz[:, 2] - station.geom_pos_w[:, self.mat, 2]
            self.picked &= ~on_mat
            # A tool already at the dispenser must not count as a free lift.
            self.picked |= grasp & ~on_mat & (height > .11) & (fork < .25) & level
            grasp &= self.picked
        seated = (fork > .25) & aligned & level & grasp
        pressing = (travel >= .004) & (pad > .2) & seated
        self.press = (self.press + 1) * pressing
        # An interrupted dose does not count. A completed dose stays in the basket.
        full = self.fill >= self.duration
        grinding = ((self.press >= round(.08 * FPS)) | (self.fill > 0)) & seated
        self.fill = torch.where(full, self.fill, (self.fill + 1) * grinding)
        delta = xyz - station.geom_pos_w[:, self.mat]
        over_mat = ((delta[:, 0].abs() < .127) & (delta[:, 1].abs() < .084)
                    & (delta[:, 2] > .09) & (delta[:, 2] < .18))
        returned = full & over_mat & level & (travel < .0005) & (fork < .25) & (pad < .2)
        returned &= grasp
        self.hold = (self.hold + 1) * returned
        # Do not pay for holding the switch down after the trigger.
        overload = (fork - 12).clamp_min(0) + (pad - 6).clamp_min(0)
        return (.25 * (seated & ~full) + .75 * (grinding & ~full) + returned.float()
                + (self.hold >= round(1.5 * FPS)).float() - .1 * overload)
