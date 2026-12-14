"""Deterministic residual policy for evaluating one floating H2 environment.

This is a feedback baseline, not a trained network. The scratch MjData is used
for Jacobians and bias only. Only env.step(action) changes simulation state.
"""
import mujoco as mj
import numpy as np

from . import FPS


def pose_error(data, body, goal, rotation):
    delta = np.empty(6)
    delta[:3] = goal - data.xpos[body]
    mj.mju_subQuat(delta[3:], rotation, data.xquat[body])
    delta[3:] = .06 * data.xmat[body].reshape(3, 3) @ delta[3:]
    return delta


class Baseline:
    def __init__(self, model, clip):
        self.model = model
        self.clip = dict(clip)
        self.data = mj.MjData(model)
        self.arms = []
        for side, body in [("left", "basket"), ("right", "right_hand_index_1_link")]:
            start = model.joint(f"robot/{side}_shoulder_pitch_joint").dofadr[0]
            self.arms.append((start, model.body("robot/" + body).id, list(clip["body_names"]).index(body)))
        dofs = model.jnt_dofadr[model.actuator_trnid[:, 0]]
        np.testing.assert_array_equal(dofs, np.arange(6, 51))
        self.upper = slice(self.arms[0][0] - 6, None)
        self.upper_dofs = dofs[self.upper]
        # Smooth the turn in the reaching arm. The original demonstration has
        # a bolted torso: sharp reversals transfer extra load onto the fork
        # when both feet and the waist are free. Do not smooth the press itself.
        moving = np.isin(clip["phase"], ("reach", "retract"))
        start, _, finger = self.arms[1]
        arm = slice(start - 6, start + 1)
        weights = np.exp(-.5 * (np.arange(-12, 13) / 5.) ** 2)
        weights /= weights.sum()
        for name, ids in (("joint_pos", arm), ("joint_vel", arm),
                          ("body_pos_w", finger), ("body_quat_w", finger)):
            raw = clip[name][:, ids]
            filtered = np.apply_along_axis(lambda x: np.convolve(x, weights, mode="same"), 0, raw)
            if name == "body_quat_w":
                filtered /= np.linalg.norm(filtered, axis=1, keepdims=True)
            self.clip[name] = clip[name].copy()
            self.clip[name][moving, ids] = filtered[moving]

    def correct(self, side, q, body, goal, rotation):
        m, d = self.model, self.data
        start = self.arms[side][0]
        for _ in range(2):
            mj.mj_kinematics(m, d)
            mj.mj_comPos(m, d)
            jac = np.zeros((6, m.nv))
            mj.mj_jacBody(m, d, jac[:3], jac[3:], body)
            arm = jac[:, start:start+7]
            arm[3:] *= .06
            delta = pose_error(d, body, goal, rotation)
            d.qpos[q] += arm.T @ np.linalg.solve(arm @ arm.T + .0005 * np.eye(6), delta)

    def arms_target(self, qpos, frame):
        m, d, a = self.model, self.data, self.clip
        d.qpos[:] = qpos
        ref = a["joint_pos"][frame].astype(float)
        for side, (start, body, index) in enumerate(self.arms):
            # Six floating-base velocities but seven base coordinates (quaternion).
            ids = slice(start - 6, start - 6 + 7)
            q = slice(start + 1, start + 8)
            d.qpos[q] = ref[ids]
            goal = a["body_pos_w"][frame, index].astype(float)
            # Contact targets require a small preload relative to measured poses.
            if side == 0:
                goal[2] -= .0011 * min(1., a["fork_n"][frame] / 6.)
            else:
                axis = m.joint("station/travel").axis
                goal += axis * .001 * min(1., max(0., a["travel"][frame] / .004))
            self.correct(side, q, body, goal, a["body_quat_w"][frame, index].astype(float))
            ref[ids] = d.qpos[q]
        return ref

    def targets(self, qpos, frame):
        m, d, a = self.model, self.data, self.clip
        ref = self.arms_target(qpos, frame)
        # Gravity compensation and midpoint velocity feed-forward.
        mj.mj_fwdPosition(m, d)
        mj.mj_fwdVelocity(m, d)
        u = self.upper
        vel = a["joint_vel"][frame, u]
        ref[u] += (d.qfrc_bias[self.upper_dofs] - m.actuator_biasprm[u, 2] * vel) / m.actuator_gainprm[u, 0]
        ref[u] += .5 / FPS * vel
        return np.clip(ref, *m.actuator_ctrlrange.T)
