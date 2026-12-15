"""Robot-only state estimation and arm-load residuals for planted, standing H2."""
from __future__ import annotations

import mujoco as mj
import numpy as np

from coforobo.control.proprio import SIDES, Packet, actuator_map, imu_offsets
from coforobo.paths import OUT

DT = .001


def rotation(q: np.ndarray) -> np.ndarray:
    mat = np.empty(9)
    mj.mju_quat2Mat(mat, q/np.linalg.norm(q))
    return mat.reshape(3, 3)


class StandingH2:
    """Fixed-stance FK odometry with dual-IMU orientation and rate fusion.

    This is not a walking estimator. The origin is the calibrated standing
    workspace; a common slip of both feet is not observable in this model.
    """
    def __init__(self, sink_mm: float = .80) -> None:
        if not 0 <= sink_mm <= 3.:
            raise ValueError('Invalid standing sole compression')
        m = self.model = mj.MjModel.from_xml_path(str(OUT / 'wbc_pickup_h2.xml'))
        d = self.data = mj.MjData(m)
        if (m.nq, m.nv, m.nu) != (52, 51, 45):
            raise ValueError('Expected only the floating H2 and hands')
        self.order = actuator_map(m)
        self.joints = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        self.rates = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        self.torso = m.body('torso_link').id
        self.feet = [m.body(side+'_ankle_pitch_link').id for side in SIDES]
        self.hands = [m.body(side+'_hand_mount').id for side in SIDES]
        self.arms = [self.rates[i:i+7] for i in (17, 31)]
        self.jp, self.jr = np.empty((2, 3, m.nv))
        self.offset = imu_offsets()[0]
        mj.mj_kinematics(m, d)
        self.anchor = self.sole_center() - [0., 0., sink_mm*.001]
        self.prev_v: np.ndarray | None = None
        self.prev_xyz: np.ndarray | None = None
        self.residual: np.ndarray = np.zeros(45)
        self.wrench: np.ndarray = np.zeros((2, 6))
        self.acc: np.ndarray = np.zeros(3)
        self.disagreement: float = 0.

    def sole_center(self) -> np.ndarray:
        # Midpoint of front and rear sole pads, not an actual contact reading.
        feet = self.data.xpos[self.feet]
        frames = self.data.xmat[self.feet].reshape(2, 3, 3)
        local = np.array([[.0375, .0365, -.058], [.0375, -.0365, -.058]])
        return (feet + np.einsum('ijk,ik->ij', frames, local)).mean(axis=0)

    def update(self, packet: Packet) -> mj.MjData:
        m, d = self.model, self.data
        d.qpos[self.joints] = packet.q[self.order]
        d.qvel[self.rates] = packet.dq[self.order]
        # Neutral root in scratch FK gives pelvis-from-torso and the relative
        # angular rate due to the three waist joints, not simulator odometry.
        d.qpos[:7] = [0., 0., 0., 1., 0., 0., 0.]
        d.qvel[:6] = 0.
        mj.mj_kinematics(m, d)
        mj.mj_comPos(m, d)
        mj.mj_jacBody(m, d, None, self.jr, self.torso)
        pt = d.xmat[self.torso].reshape(3, 3)
        pelvis, torso = packet.imu
        rp = rotation(pelvis[:4])
        rt = rotation(torso[:4]) @ pt.T
        self.disagreement = float(np.linalg.norm(rp-rt))
        if self.disagreement > .15:
            raise ValueError('Inconsistent torso and pelvis IMU orientations')
        qp, qt = np.empty(4), np.empty(4)
        mj.mju_mat2Quat(qp, rp.ravel())
        mj.mju_mat2Quat(qt, rt.ravel())
        q = qp + (qt if qp @ qt >= 0 else -qt)
        d.qpos[3:7] = q/np.linalg.norm(q)
        omega = .5*(pelvis[4:7] + pt @ torso[4:7] - self.jr @ d.qvel)
        d.qvel[3:6] = omega
        mj.mj_kinematics(m, d)
        d.qpos[:3] = self.anchor - self.sole_center()
        if self.prev_xyz is not None:
            d.qvel[:3] = (d.qpos[:3]-self.prev_xyz)/DT
        self.prev_xyz = d.qpos[:3].copy()
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        if self.prev_v is not None:
            # Backward difference only. Translate specific force at the
            # offset IMU to linear acceleration at the floating root.
            accel = (d.qvel - self.prev_v)/DT
            lever = np.cross(accel[3:6], self.offset) + np.cross(omega, np.cross(omega, self.offset))
            self.acc = rp @ (pelvis[7:]-lever) + m.opt.gravity
            accel[:3] = self.acc
            inertia = np.empty(m.nv)
            mj.mj_mulM(m, d, inertia, accel)
            expected = (inertia+d.qfrc_bias-d.qfrc_passive)[self.rates]
            # Filter the complete residual, not just acceleration; motor
            # estimates and motion must have matching bandwidth and timing.
            self.residual += .04*(expected-packet.tau[self.order]-self.residual)
            for i, (body, arm) in enumerate(zip(self.hands, self.arms, strict=True)):
                mj.mj_jacBody(m, d, self.jp, self.jr, body)
                jac = np.vstack((self.jp[:, arm], self.jr[:, arm]))
                residual = self.residual[self.order_for_arm(i)]
                # Damped Cartesian projection. Joint friction, dynamics errors
                # and multiple contacts make this a proxy, not a wrist sensor.
                self.wrench[i] = np.linalg.solve(jac @ jac.T + .0005*np.eye(6), jac @ residual)
        self.prev_v = d.qvel.copy()
        return d

    @staticmethod
    def order_for_arm(i: int) -> slice:
        return slice(17, 24) if i == 0 else slice(31, 38)
