"""Plant-only disturbances and post-hoc balance diagnostics. Not imported by the actor."""


from __future__ import annotations

from dataclasses import dataclass
from typing import Self

import mujoco as mj
import numpy as np

from coforobo.types import JsonObject, Trace

LINKS = {'torso': 'torso_link', 'head': 'head_yaw_link',
         'left_arm': 'left_wrist_roll_link', 'right_arm': 'right_wrist_roll_link'}


@dataclass(frozen=True)
class RobotPush:
    start: int
    duration: int
    fx: float
    fy: float
    target: str = 'torso'

    @property
    def link(self) -> str:
        return LINKS[self.target]

    def __post_init__(self) -> None:
        if self.target not in LINKS:
            raise ValueError('Unknown H2 link')
        if (type(self.start) is not int or type(self.duration) is not int or not 1 <= self.duration <= 300
                or not 0 <= self.start <= 28200-self.duration or not 0 < np.hypot(self.fx, self.fy) <= 120.):
            raise ValueError('Invalid robot force or interval')

    def array(self) -> np.ndarray:
        return np.array([self.start, self.duration, self.fx, self.fy])

    @classmethod
    def from_array(cls, a: np.ndarray, target: str = 'torso') -> Self:
        start, duration, x, y = a
        if int(start) != start or int(duration) != duration:
            raise ValueError('Expected millisecond-aligned pulse')
        return cls(int(start), int(duration), x, y, target)

    def apply(self, wrench: np.ndarray | None, i: int) -> None:
        # MuJoCo xfrc_applied: world force at the selected link COM. No moment or pose editing.
        if wrench is None:
            return
        if i == self.start:
            wrench[:3] = self.fx, self.fy, 0.
        elif i == self.start+self.duration:
            wrench[:3] = 0.


# Original torso experiments used the four-argument constructor.
TorsoPush = RobotPush


def recorded_push(log: Trace) -> tuple[RobotPush | None, float | None]:
    if 'robot_push' in log:
        if 'torso_push' in log:
            raise ValueError('Ambiguous push record')
        return RobotPush.from_array(log['robot_push'], str(log['robot_target'])), log['robot_force']
    if 'torso_push' in log:
        return RobotPush.from_array(log['torso_push']), log['torso_force']
    return None, None


def balance(m: mj.MjModel, qpos: np.ndarray, start: int, duration: int) -> JsonObject:
    """Use recorded physical poses only for scoring. Never infer balance in a truncated window."""
    if len(qpos) <= start or start < 50:
        return dict(observed=False, recovered=None)
    d = mj.MjData(m)
    torso = m.body('torso_link').id
    feet = [m.body(side+'_ankle_pitch_link').id for side in ('left', 'right')]
    local = np.array([[.0375, .0365, -.058], [.0375, -.0365, -.058]])
    stop = min(len(qpos), start+duration+2001)
    rows = qpos[start-50:stop]
    normals, soles = np.empty((len(rows), 3)), np.empty((len(rows), 2, 3))
    for i, q in enumerate(rows):
        d.qpos[:] = q
        mj.mj_kinematics(m, d)
        normals[i] = d.xmat[torso].reshape(3, 3)[:, 2]
        soles[i] = d.xpos[feet]+np.einsum('ijk,ik->ij', d.xmat[feet].reshape(2, 3, 3), local)
    initial = normals[:50].mean(0)
    dev = np.rad2deg(np.arccos(np.clip(normals[50:] @ (initial/np.linalg.norm(initial)), -1, 1)))
    drift = 1000*np.linalg.norm(soles[50:, :, :2]-soles[:50, :, :2].mean(0), axis=2)
    # Diagnostic only: first continuous 300 ms within 0.5 degrees of the pre-push vertical axis.
    after = dev[duration:]
    first = None
    if len(after) >= 300:
        stable = np.convolve((after <= .5).astype(int), np.ones(300, int), 'valid')
        hits = np.flatnonzero(stable == 300)
        if len(hits):
            first = int(hits[0])
    complete = stop == start+duration+2001
    return dict(observed=True, window_complete=complete, observed_ms=len(dev)-1,
                torso_deviation_deg=float(dev.max()), peak_torso_speed_deg_s=float(np.rad2deg(
                    float(np.max(np.linalg.norm(np.diff(normals[49:], axis=0), axis=1)))*1000)),
                foot_xy_max_mm=drift.max(0).tolist(), pelvis_min_m=float(rows[50:, 2].min()),
                recovered=(first is not None) if complete else None, recovery_ms=first if complete else None)
