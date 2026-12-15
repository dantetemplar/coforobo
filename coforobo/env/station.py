"""Native station mechanics for barista-v2. No reference motion or phase clock."""


from __future__ import annotations

import mujoco as mj
import numpy as np

from coforobo.scene.grind import CycleError
from coforobo.scene.pickup import PickupCycle


class StationCycle(PickupCycle):
    """Use the original contact whitelist, but trigger grinding only from physical events."""
    picked = False
    pressed_steps = 0
    fill_steps = 0

    def lost_grasp(self, grip: bool | np.ndarray, on_mat: bool, height: float) -> bool:
        return self.picked and (not grip or on_mat or height < .095)

    def step(self, phase: str | np.ndarray, target: np.ndarray | None = None) -> str | bool | None:
        if target is None:
            if not isinstance(phase, np.ndarray):
                raise TypeError('Missing target')
            goal_target = phase
        else:
            goal_target = target
        m, d = self.model, self.data
        mj.mj_step1(m, d)
        goal = goal_target[self.pos]
        speed = (goal-self.prev)/self.dt
        d.ctrl[:] = np.clip(self.command(goal, speed), *m.actuator_ctrlrange.T)
        d.qfrc_applied[:] = 0.
        controller = getattr(self, 'controller', None)
        if controller is not None:
            tau_ff = getattr(controller, 'tau_ff', None)
            if tau_ff is not None and np.any(tau_ff):
                d.qfrc_applied[self.vel] = tau_ff
        self.prev = goal
        pos, vel = d.qpos.copy(), d.qvel.copy()
        travel = d.joint('travel').qpos.item()
        mj.mj_step2(m, d)
        if d.warning.number.any() or not np.isfinite(d.qpos).all():
            raise FloatingPointError('Invalid MuJoCo step')
        fork, pad = self.contacts('physical cycle')
        grip = self.trace['grip_n'][-1].min() > .5
        on_mat = self.trace['mat_n'][-1] >= .1
        basket = d.body('basket')
        xyz = basket.xpos.copy()
        level = basket.xmat[8] > np.cos(np.deg2rad(3))
        aligned = np.linalg.norm(xyz-d.site('dose_target').xpos) < .006
        height = xyz[2]-self.floor_z
        self.picked |= grip and not on_mat and level and height > .110 and fork < .25
        seated = self.picked and grip and level and aligned and fork > .25
        pressing = seated and travel >= .004 and pad > .2
        self.pressed_steps = self.pressed_steps + 1 if pressing else 0
        if self.fill_steps < 3500 and seated and (self.pressed_steps >= 80 or self.fill_steps):
            self.fill_steps += 1
        self.dose = self.fill_steps/3500
        delta = xyz-d.geom('mat').xpos
        footprint = np.all(np.abs(delta[:2])+.043 <= m.geom('mat').size[:2])
        steady = footprint and .09 < delta[2] < .18 and level and np.abs(vel).max() < .015
        for key, value in dict(qpos=pos, qvel=vel, ctrl=d.ctrl.copy(), basket_xyz=xyz, travel=travel,
                               fork_n=fork, pad_n=pad, dose=self.dose, steady=steady).items():
            self.trace[key].append(value)
        # Return physical failures *after* recording the offending sample.
        if self.lost_grasp(grip, on_mat, height):
            return 'Lost grasp or dropped tool'
        if pad > 6. or travel > .008:
            return 'Button overload'
        if pad > .2 and not seated:
            return 'Button pressed without seated basket'
        if 0 < self.fill_steps < 3500 and not seated:
            return 'Interrupted dose'
        if self.fill_steps and not level:
            return 'Tilted loaded basket'
        return None

    def check(self) -> None:
        if self.fill_steps != 3500:
            raise CycleError('Missing fixed dose')
