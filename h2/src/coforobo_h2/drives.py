"""H2 actuator model from official Unitree sources (v3, 2026-12-14).

Official H2 position-PD configuration from unitreerobotics/unitree_rl_lab,
branch isaaclab3.0, UNITREE_H2_CFG (assets/robots/unitree.py):
effort and velocity limits, stiffness/damping, armature=0.01.
The same Kp/Kd, effort limits and armature are listed in
unitreerobotics/unitree_rl_mjlab, src/assets/robots/unitree_h2/h2_constants.py.
See h2/README.md for pinned source links and asset provenance.
Joint damping 0.05, default armature 0.01 and joint frictionloss 0.2 come
from Unitree's data/h2/h2_mujoco.xml. Dex3 hand actuators are not part of
the H2 body tables; their model values are unchanged. kp/kd are commanded
controller parameters (SDK2 LowCmd tau = tau_ff + kp*(q_des-q) + kd*(dq_des-dq)),
fixed here to the Unitree RL training/deployment configuration.

Single source of truth for both runtimes:
- plain MuJoCo: ``apply(model)`` and ``apply_spec(spec)``;
- wbc-mjlab: ``apply_spec(spec)`` in the entity ``spec_fn`` plus the kp/kd
  table exposed by ``coforobo_h2.model.pd_gains``.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Protocol, TypedDict

import mujoco as mj
import numpy as np

VERSION = 'h2-official-drives-1'


class DriveParams(TypedDict):
    kp: float
    kd: float
    effort: float
    velocity: float
    armature: float
    group: str
    source: str
# group -> (kp, kd, effort_limit, velocity_limit, armature)
RL_LAB = {
    'hip': (200., 4., 360., 20., .01),
    'ankle_roll': (40., 2., 19., 100.7, .01),
    'ankle_pitch': (40., 2., 66., 28.61, .01),
    'waist': (150., 3., 120., 28.375, .01),
    'shoulder_pitch': (40., 2., 54., 21.9, .01),
    'arm': (40., 2., 54., 18.7, .01),
    'wrist': (20., 1., 25., 37.7, .01),
    'head': (30., 1., 50., 10., .01),
}
GROUPS = [
    (r'.*_hip_(pitch|roll|yaw)_joint', 'hip'),
    (r'.*_knee_joint', 'hip'),
    (r'.*_ankle_roll_joint', 'ankle_roll'),
    (r'.*_ankle_pitch_joint', 'ankle_pitch'),
    (r'waist_(yaw|roll|pitch)_joint', 'waist'),
    (r'.*_shoulder_pitch_joint', 'shoulder_pitch'),
    (r'(.*_shoulder_(roll|yaw)_joint|.*_elbow_joint|.*_wrist_roll_joint)', 'arm'),
    (r'.*_wrist_(pitch|yaw)_joint', 'wrist'),
    (r'head_(pitch|yaw)_joint', 'head'),
]


def params(name: str) -> DriveParams | None:
    for pattern, group in GROUPS:
        if re.fullmatch(pattern, name):
            kp, kd, effort, velocity, armature = RL_LAB[group]
            return DriveParams(kp=kp, kd=kd, effort=effort, velocity=velocity, armature=armature,
                           group=group, source='unitree_rl_lab isaaclab3.0 UNITREE_H2_CFG')
    return None


def table(names: Iterable[str]) -> dict[str, DriveParams]:
    result: dict[str, DriveParams] = {}
    for n in names:
        value = params(n)
        if value is not None:
            result[n] = value
    return result


def apply(model: mj.MjModel) -> dict[str, DriveParams]:
    """Rewrite body position servos of a compiled model in place; returns changed joints."""
    changed = {}
    for a in range(model.nu):
        j = model.actuator_trnid[a, 0]
        name = model.joint(j).name
        p = params(name)
        if p is None:
            continue
        if model.actuator_gaintype[a] != 0 or model.actuator_biastype[a] != 1:
            raise ValueError('Expected position servos')
        d = model.jnt_dofadr[j]
        model.dof_armature[d] = p['armature']
        model.actuator_gainprm[a, 0] = p['kp']
        model.actuator_biasprm[a, 0] = 0.
        model.actuator_biasprm[a, 1] = -p['kp']
        model.actuator_biasprm[a, 2] = -p['kd']
        model.actuator_forcerange[a] = [-p['effort'], p['effort']]
        changed[name] = p
    return changed


def apply_spec(spec: mj.MjSpec) -> dict[str, DriveParams]:
    """Apply the same table to an uncompiled MjSpec (mjlab entity ``spec_fn``)."""
    changed = {}
    for actuator in spec.actuators:
        name = actuator.target or actuator.name
        p = params(name)
        if p is None:
            continue
        if (actuator.gaintype != mj.mjtGain.mjGAIN_FIXED
                or actuator.biastype != mj.mjtBias.mjBIAS_AFFINE):
            raise ValueError(f'Expected a position servo for {name!r}')
        actuator.gainprm[0] = p['kp']
        actuator.biasprm[0] = 0.
        actuator.biasprm[1] = -p['kp']
        actuator.biasprm[2] = -p['kd']
        actuator.forcerange = [-p['effort'], p['effort']]
        joint = spec.joint(name)
        joint.armature = p['armature']
        changed[name] = p
    return changed


class ServoGains(Protocol):
    kp: np.ndarray
    kv: np.ndarray


def sync_servo(model: mj.MjModel, servo: ServoGains) -> ServoGains:
    """Make h2_servo's internal gains match the model (gravity and speed feedforward)."""
    servo.kp = model.actuator_gainprm[:, 0].copy()
    servo.kv = -model.actuator_biasprm[:, 2].copy()
    if hasattr(servo, 'force_range'):
        setattr(servo, 'force_range', model.actuator_forcerange.copy())
    return servo
