"""Robot-only low-level whole-body stabilizer shared by MuJoCo and mjlab."""
from __future__ import annotations

from typing import Protocol

import mujoco as mj
import numpy as np


class ReliefObserver(Protocol):
    def fraction(self, target: np.ndarray, measured: np.ndarray) -> float: ...


class Servo:
    def __init__(self, model: mj.MjModel, relief_mm: float = 0., *, observer: ReliefObserver | None = None,
                 yaw_damping: float = 0., descent_lead_ms: float = 0.) -> None:
        if not 0 <= relief_mm <= 2:
            raise ValueError('Relief must be between 0 and 2 mm')
        if observer is not None and not relief_mm:
            raise ValueError('Specify a nonzero relief bound with an observer')
        if not 0 <= yaw_damping <= 3.:
            raise ValueError('Extra yaw damping must be between zero and three times nominal')
        if not 0 <= descent_lead_ms <= 60.:
            raise ValueError('Descent lead must be between 0 and 60 ms')
        self.lead_s: float = descent_lead_ms * .001
        self.last_height: float | None = None
        self.lead = 0.
        self.preload = 0.
        self.yaw_damping = yaw_damping
        self.waist = model.actuator('waist_yaw_joint').id
        self.model = model
        self.observer = observer
        self.max_relief = relief_mm * .001
        self.relief = 0.
        self.thumb = model.actuator('left_hand_thumb_0_joint').id
        joints = model.actuator_trnid[:, 0]
        self.pos = model.jnt_qposadr[joints]
        self.vel = model.jnt_dofadr[joints]
        self.kp = model.actuator_gainprm[:, 0]
        self.kv = -model.actuator_biasprm[:, 2]
        self.force_range = model.actuator_forcerange.copy()
        self.teacher_kp: np.ndarray | None = None
        self.teacher_kd: np.ndarray | None = None
        self.tau_ff = np.zeros(model.nu)
        self.nominal = mj.MjData(model)
        self.measured = mj.MjData(model)
        self.jac = np.zeros((6, model.nv))
        self.damping = .00008 * np.eye(6)
        self.arms = []
        for side, link in [("left", "left_hand_mount"), ("right", "right_hand_index_1_link")]:
            start = model.actuator(side + "_shoulder_pitch_joint").id
            self.arms.append((slice(start, start + 7), model.body(link).id))
        self.upper = slice(self.arms[0][0].start, None)
        self.ankles = [model.actuator(side + "_ankle_pitch_joint").id for side in ("left", "right")]

    def compliance(self, desired: np.ndarray, qpos: np.ndarray) -> None:
        # When a grasped handle is pushed upwards against the fingers, the
        # compliant thumb bends away from its setpoint. Back off slightly in
        # world Z. This proxy needs no force reading or object coordinates.
        if self.observer is None:
            delta = desired[self.thumb] - qpos[self.pos[self.thumb]]
            fraction = min(1., max(0., (delta - .003) / .004))
        else:
            hand = slice(self.thumb, self.thumb+7)
            fraction = self.observer.fraction(desired[hand], qpos[self.pos[hand]])
            if not 0 <= fraction <= 1:
                raise ValueError('Unbounded compliance demand')
        demand = self.max_relief * fraction
        # Low-pass rather than instantaneous motion at 1 kHz. Release slowly
        # to avoid chatter when unloading the thumb.
        gain = .022 if demand > self.relief else .009
        self.relief += gain * (demand - self.relief)

    def anticipate_descent(self, desired: np.ndarray, height: float) -> None:
        # Bounded first-order lead on the *commanded* left wrist motion when
        # carrying. No target geometry, sensed support, progress or episode time.
        # This servo receives one sample per ms in both environments.
        velocity = 0. if self.last_height is None else 1000*(height - self.last_height)
        self.last_height = height
        lead = 0.
        if desired[self.thumb+1] > .125:
            lead = min(.0004, max(0., -velocity*self.lead_s))
        self.lead += .03 * (lead - self.lead)

    def enable_teacher_feedforward(self, kp: np.ndarray, kd: np.ndarray) -> None:
        """Reproduce the legacy teacher PD torque through official drive feedforward.

        The torque is clipped to the official actuator force range before use;
        no simulated pose or object state is touched.
        """
        if kp.shape != self.kp.shape or kd.shape != self.kp.shape:
            raise ValueError('Teacher gain shape mismatch')
        self.teacher_kp = kp.copy()
        self.teacher_kd = kd.copy()

    def command(self, desired: np.ndarray, speed: np.ndarray, qpos: np.ndarray,
                qvel: np.ndarray, bias: np.ndarray) -> np.ndarray:
        # Both feet are free. Correct the wrist goals for measured torso motion
        # in scratch data, never by setting the simulated robot or object pose.
        m = self.model
        ref, sensed = self.nominal, self.measured
        ref.qpos[self.pos] = desired
        # Only floating base odometry and actuated encoders. Passive station
        # and holder states must never enter the stabilizer's kinematics.
        sensed.qpos[:7] = qpos[:7]
        sensed.qpos[self.pos] = qpos[self.pos]
        mj.mj_kinematics(m, ref)
        if self.max_relief:
            self.compliance(desired, qpos)
        if self.lead_s:
            self.anticipate_descent(desired, ref.xpos[self.arms[0][1], 2])
        corrected = desired.copy()
        for _ in range(2):
            sensed.qpos[self.pos[self.upper]] = corrected[self.upper]
            mj.mj_kinematics(m, sensed)
            mj.mj_comPos(m, sensed)
            for arm, body in self.arms:
                mj.mj_jacBody(m, sensed, self.jac[:3], self.jac[3:], body)
                jac = self.jac[:, self.vel[arm]]
                jac[3:] *= .06
                error = np.empty(6)
                error[:3] = ref.xpos[body] - sensed.xpos[body]
                if body == self.arms[0][1]:
                    error[2] += self.relief - self.lead - self.preload
                mj.mju_subQuat(error[3:], ref.xquat[body], sensed.xquat[body])
                error[3:] = .06 * sensed.xmat[body].reshape(3, 3) @ error[3:]
                corrected[arm] += jac.T @ np.linalg.solve(jac @ jac.T + self.damping, error)
        ctrl = corrected.copy()
        u = self.upper
        ctrl[u] += (bias[self.vel[u]] + self.kv[u] * speed[u]) / self.kp[u]
        # Near upright, twice the y component of the pelvis quaternion is pitch.
        ctrl[self.ankles] = .45 * 2 * qpos[5] + .06 * qvel[4]
        if self.yaw_damping:
            # Encoder-only velocity feedback, no changes to MuJoCo dynamics,
            # actuator force bounds, or the actor's nominal waist target.
            i = self.waist
            ctrl[i] -= self.yaw_damping * self.kv[i] * qvel[self.vel[i]] / self.kp[i]
        self.tau_ff.fill(0.)
        if self.teacher_kp is not None and self.teacher_kd is not None:
            qj = qpos[self.pos]
            qdj = qvel[self.vel]
            corrected = ctrl.copy()
            u = self.upper
            corrected[u] -= (bias[self.vel[u]] + self.kv[u] * speed[u]) / self.kp[u]
            extra = np.zeros(len(self.pos))
            extra[u] = ((self.teacher_kp[u] - self.kp[u]) * (corrected[u] - qj[u])
                        + (self.teacher_kd[u] - self.kv[u]) * (speed[u] - qdj[u]))
            sel = np.ones(len(self.pos), dtype=bool)
            sel[u] = False
            extra[sel] = ((self.teacher_kp[sel] - self.kp[sel]) * (corrected[sel] - qj[sel])
                          - (self.teacher_kd[sel] - self.kv[sel]) * qdj[sel])
            tau_pd = self.kp * (ctrl - qj) - self.kv * qdj
            lo, hi = self.force_range[:, 0], self.force_range[:, 1]
            tau_pd_c = np.clip(tau_pd, lo, hi)
            self.tau_ff = np.clip(tau_pd_c + extra, lo, hi) - tau_pd_c
        return ctrl
