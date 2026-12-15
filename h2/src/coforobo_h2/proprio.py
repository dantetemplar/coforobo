"""Sensor boundary for H2 in SDK2 PR order, with two optional Dex3-1 hands.

MuJoCo jointactuatorfrc is a noiseless actuator-side proxy for tau_est, not a
contact measurement. No framepos, framevel, joint acceleration or fixture data.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import mujoco as mj
import numpy as np

from . import resources

SIDES = ('left', 'right')
LEGS = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_roll', 'ankle_pitch')
ARMS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
BODY = tuple(f'{s}_{j}_joint' for s in SIDES for j in LEGS) + (
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint') + tuple(
    f'{s}_{j}_joint' for s in SIDES for j in ARMS) + ('head_pitch_joint', 'head_yaw_joint')
HANDS = tuple(f'{side}_hand_{digit}_{joint}_joint'
              for side, order in [('left', ('thumb', 'middle', 'index')),
                                  ('right', ('thumb', 'index', 'middle'))]
              for digit in order for joint in range(3 if digit == 'thumb' else 2))
JOINTS = BODY + HANDS
IMUS = ('imu', 'secondary_imu')
MOTORS = [('q', mj.mjtSensor.mjSENS_JOINTPOS), ('dq', mj.mjtSensor.mjSENS_JOINTVEL),
          ('tau', mj.mjtSensor.mjSENS_JOINTACTFRC)]
INERTIAL = [('quat', mj.mjtSensor.mjSENS_FRAMEQUAT, 4), ('gyro', mj.mjtSensor.mjSENS_GYRO, 3),
            ('acc', mj.mjtSensor.mjSENS_ACCELEROMETER, 3)]


def imu_offsets() -> np.ndarray:
    root = ET.parse(resources.H2_URDF)
    positions = []
    for link, parent in (('pelvis', 'pelvis'), ('torso', 'torso_link')):
        joint = root.find(f"joint[@name='imu_in_{link}_joint']")
        if joint is None:
            raise ValueError('Missing IMU joint')
        parent_el = joint.find('parent')
        if parent_el is None or parent_el.get('link') != parent or joint.get('type') != 'fixed':
            raise ValueError('Unexpected IMU parent')
        origin = joint.find('origin')
        if origin is None:
            raise ValueError('Missing IMU origin')
        rpy = origin.get('rpy')
        xyz = origin.get('xyz')
        if rpy is None or xyz is None:
            raise ValueError('Missing IMU transform')
        if np.any([float(v) for v in rpy.split()]):
            raise ValueError('IMU mounting rotation requires calibration')
        positions.append(np.array([float(v) for v in xyz.split()]))
    return np.stack(positions)


def instrument(spec: mj.MjSpec) -> mj.MjSpec:
    """Attach telemetry before compilation. Works on the assembled H2, not the locked teacher."""
    for label, kind in MOTORS:
        for name in JOINTS:
            spec.add_sensor(name=f'h2_{label}_{name}', type=kind, objtype=mj.mjtObj.mjOBJ_JOINT, objname=name)
    for site, xyz in zip(IMUS, imu_offsets(), strict=True):
        spec.site(site).pos[:] = xyz
        for label, kind, _ in INERTIAL:
            spec.add_sensor(name=f'h2_{site}_{label}', type=kind, objtype=mj.mjtObj.mjOBJ_SITE, objname=site)
    return spec


def actuator_map(robot: mj.MjModel) -> np.ndarray:
    """Indices into a 45-element SDK vector in the order required by Servo and DINO."""
    names = [robot.joint(j).name for j in robot.actuator_trnid[:, 0]]
    if len(names) != 45 or set(names) != set(JOINTS):
        raise ValueError('Expected 31 H2 and 14 Dex3 joints')
    return np.array([JOINTS.index(name) for name in names])


class MotorLike(Protocol):
    q: float
    dq: float
    tau_est: float


class ImuLike(Protocol):
    quaternion: Sequence[float]
    gyroscope: Sequence[float]
    accelerometer: Sequence[float]


class LowStateLike(Protocol):
    motor_state: Sequence[MotorLike]
    imu_state: ImuLike


class HandStateLike(Protocol):
    motor_state: Sequence[MotorLike]


@dataclass(frozen=True)
class Packet:
    # First 31 in SDK2 H2 order, then two sets of seven Dex3 motors.
    q: np.ndarray
    dq: np.ndarray
    tau: np.ndarray
    imu: np.ndarray  # pelvis, torso: wxyz, local rad/s, specific force in m/s²
    touch: np.ndarray  # left and right: 33 calibrated normal loads in N each

    def __post_init__(self) -> None:
        for value, shape in ((self.q, (45,)), (self.dq, (45,)), (self.tau, (45,)),
                             (self.imu, (2, 10)), (self.touch, (2, 33))):
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f'Expected finite sensor data of shape {shape}')
        if np.max(abs(np.linalg.norm(self.imu[:, :4], axis=1)-1.)) > .01:
            raise ValueError('Invalid IMU quaternion')

    @classmethod
    def from_sdk(cls, low: LowStateLike, torso: ImuLike, left: HandStateLike,
                 right: HandStateLike, calibrated_touch: Sequence[Sequence[float]]) -> Packet:
        """Read already synchronized SDK2 Python messages. Caller verifies PR mode and freshness."""
        if len(low.motor_state) < 31 or len(left.motor_state) != 7 or len(right.motor_state) != 7:
            raise ValueError('Missing H2 or Dex3 motor state')
        motors = [*low.motor_state[:31], *left.motor_state, *right.motor_state]
        imu = np.array([[*i.quaternion, *i.gyroscope, *i.accelerometer] for i in (low.imu_state, torso)], dtype=float)
        fields = [np.array([getattr(m, k) for m in motors], dtype=float) for k in ('q', 'dq', 'tau_est')]
        return cls(*fields, imu, np.array(calibrated_touch, dtype=float))


class SensorBus:
    """Sample q, dq and attitude at step1; latch torque/accelerometer/touch at step2.

    Do not read acceleration-stage sensors at step1: a camera forward pass
    could have recomputed them with a different motor command.
    """
    def __init__(self, model: mj.MjModel, prefix: str = '') -> None:
        def adr(name: str) -> int:
            return int(model.sensor(prefix+'h2_'+name).adr[0])
        self.q: np.ndarray
        self.dq: np.ndarray
        self.tau: np.ndarray
        self.q, self.dq, self.tau = [np.array([adr(f'{k}_{name}') for name in JOINTS]) for k, _ in MOTORS]
        self.inertial: np.ndarray = np.array([[adr(site+'_'+k)+j for k, _, n in INERTIAL for j in range(n)] for site in IMUS])
        self.reset()

    def reset(self) -> None:
        self.last_tau: np.ndarray = np.zeros(45)
        self.last_acc: np.ndarray = np.array([[0., 0., 9.81]]*2)
        self.last_touch: np.ndarray = np.zeros((2, 33))

    def read(self, sensordata: np.ndarray) -> Packet:
        imu = np.empty((2, 10))
        imu[:, :7] = sensordata[self.inertial[:, :7]]
        imu[:, 7:] = self.last_acc
        return Packet(sensordata[self.q].astype(float), sensordata[self.dq].astype(float),
                      self.last_tau, imu, self.last_touch)

    def latch(self, sensordata: np.ndarray, touch: np.ndarray) -> None:
        self.last_tau = sensordata[self.tau].astype(float)
        self.last_acc = sensordata[self.inertial[:, 7:]].astype(float)
        self.last_touch = touch.copy()
