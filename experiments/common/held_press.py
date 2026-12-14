"""Continuous physical left grip while the right palm tamps. Privileged H2 teacher."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.world.motion import ik
from coforobo.world.pickup_motion import arm_bounds, wrist_pose
from experiments.common.cell_teacher import distribute
from experiments.common.palm_press import Tamp, smooth
from experiments.common.press_cell import PressCell
from experiments.common.tamp_scene import TampCycle


VERSION = 'held-press-1'
PLACE = (.415, .050, -10., .0002, .0005)


class HeldCell(PressCell):
    # Enabled only by the privileged teacher after two stable support contacts.
    support_n = 0.
    travel = 0.
    response = 1.e-6

    def step(self, target):
        self.nominal = target[self.pos]
        if self.support_n and self.trace['heel_n']:
            # Compensate for unload of the heel as the other arm takes weight.
            # Move only by commanding the left arm; never alter the free tool.
            error = self.support_n-self.trace['heel_n'][-1]
            self.travel = np.clip(self.travel+np.clip(self.response*error, -5e-6, 5e-6), -.00035, .002)
            jac = np.empty((6, self.model.nv))
            mj.mj_jacBody(self.model, self.data, jac[:3], jac[3:], self.model.body('left_hand_mount').id)
            target = target.copy()
            target[24:31] -= np.linalg.pinv(jac[:, 23:30])[:, 2]*self.travel
        if abs(target[self.pos]-self.prev).max() > .004:
            raise ValueError('Discontinuous corrected command')
        return super().step(target)

    def lost_grasp(self, grip, on_mat, height):
        # Unlike the archived press, landing is never permission to let go.
        if self.free_left and not on_mat:
            return True
        return TampCycle.lost_grasp(self, grip, on_mat, height)


class HeldTamp(Tamp):
    plant = HeldCell

    def prepare(self, placement=PLACE):
        for kind, value in [('pickup', 1.), ('grind', 0.)]:
            self.act(kind, value)
            if self.error:
                raise ValueError(self.error)
        self.place(*placement)
        self.cell.support_n = 6.

    def place(self, x, y, yaw, sink, lead, radius=1.65):
        # Change only motor goals. Rotate while airborne, not against mat friction.
        self.spread['before_mm'] = float(1000*np.std(self.bed.surface()))
        self.execute('distribute', distribute(self.model, self.last, abs(radius), np.sign(radius)))
        centre = np.array([x, y, 1.190])
        heel = centre[:2]-.175*np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
        if (np.any(np.abs(heel-[.39, 0.])+.012 > [.17, .127]) or
                np.any(np.abs(centre[:2]-[.39, 0.])+.043 > [.17, .127])):
            raise ValueError('Holder or heel outside mat')
        start = np.r_[self.cell.domain.pose[:2], 1.190]
        yaw0 = self.cell.domain.pose[2]
        pose = [self.last]
        for u in np.linspace(0., 1., 51)[1:]:
            pose.append(wrist_pose(self.model, pose[-1], start+u*(centre-start), yaw0+u*(yaw-yaw0)))
        self.execute('turn', smooth(pose, 2450))
        pose = [self.last]
        for z in np.linspace(centre[2], 1.075, 41)[1:]:
            pose.append(wrist_pose(self.model, pose[-1], np.r_[x, y, z], yaw))
        self.execute('lower', smooth(pose, 1850))
        self.execute('hover', np.tile(self.last, (350, 1)))
        self.status('hover')
        self.land(yaw, sink, lead)
        self.execute('stabilize', np.tile(self.last, (500, 1)))
        self.spread['after_mm'] = float(1000*np.std(self.bed.surface()))
        self.status('seat')
        for _ in range(3):
            if self.cell.free_left:
                break
            self.reseat()
            self.status('reseat')
        if not self.cell.free_left:
            raise ValueError('Missing stable mat support')

    def land(self, yaw, sink, lead):
        m = self.model
        d = mj.MjData(m)
        d.qpos[:] = self.last
        mj.mj_kinematics(m, d)
        wrist = d.body('left_hand_mount')
        tool = self.cell.data.body('basket')
        normal = tool.xmat.reshape(3, 3)[:, 2]
        side = Rotation.from_euler('z', yaw, degrees=True).apply([0., 1., 0.])
        tilt = np.cross(normal, [0., 0., 1.])-side*lead/.175
        dz = 1.065-sink-tool.xpos[2]
        path = [self.last]
        for u in np.linspace(0., 1., 21)[1:]:
            adjust = Rotation.from_rotvec(u*tilt).as_matrix()
            goal = wrist.xpos+(adjust-np.eye(3)) @ (wrist.xpos-tool.xpos)+[0., 0., dz*u]
            path.append(ik(m, path[-1], 'left', 'left_hand_mount', goal, adjust @ wrist.xmat.reshape(3, 3),
                           bounds=arm_bounds(m, 'left'), orientation_weight=.1, seed_weight=.0001))
        self.execute('land', smooth(path, 1250))

    def coordinate_left(self, carry):
        # The right arm's carry includes a forward torso lean. Cancel the induced
        # movement of the left wrist through arm IK, not a constraint on the tool.
        m = self.model
        d = mj.MjData(m)
        d.qpos[:] = carry[0]
        mj.mj_kinematics(m, d)
        wrist = d.body('left_hand_mount')
        for i in range(1, len(carry)):
            pose = carry[i]
            pose[24:31] = carry[i-1][24:31]
            carry[i] = ik(m, pose, 'left', 'left_hand_mount', wrist.xpos, wrist.xmat.reshape(3, 3),
                          bounds=arm_bounds(m, 'left'), orientation_weight=.1, seed_weight=.0001)

    def check(self, key):
        super().check(key)
        if key in ('plateau', 'withdrawn', 'near'):
            self.status('hold_'+key)

    def status(self, name):
        t = self.cell.trace
        if len(t['grip_n']):
            q = self.cell.data.qpos
            print(name, self.tick, 'L', t['grip_n'][-1].round(2), 'support',
                  np.round([t['base_n'][-1], t['heel_n'][-1]], 2), 'position', q[53:56].round(5),
                  'yaw', round(45+Rotation.from_quat(q[[57, 58, 59, 56]]).as_euler('ZYX', degrees=True)[0], 2),
                  'up', self.cell.data.body('basket').xmat.reshape(3, 3)[:2, 2].round(5),
                  'relief', round(1000*self.cell.controller.servo.relief, 3), 'travel', round(1000*self.cell.travel, 3), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('branch', type=Path)
    parser.add_argument('--place', type=float, nargs=5)
    parser.add_argument('--right', type=float, nargs=2, default=[55., .115])
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--support', nargs=2, type=float, default=[6., 1.])
    args = parser.parse_args()
    run = HeldTamp.resume(args.branch)
    run.cell.free_left = False
    try:
        run.place(*(args.place or PLACE))
        if args.checkpoint:
            run.checkpoint(args.checkpoint)
        run.cell.support_n = args.support[0]
        run.cell.response = args.support[1]*1e-6
        run.pickup(yaw_end=args.right[0], incline=args.right[1])
        run.press()
        run.put_back()
    finally:
        run.status('end')
        t = run.cell.trace
        load = np.asarray(t['tamp_n']) > .5
        if load.any():
            h = np.asarray(t['heel_n'])[load]
            print('contact', load.sum(), 'heel minimum', h.min(), 'unloaded', (h <= .1).sum(),
                  'peak', max(t['tamp_n']), 'grip min', np.min(t['grip_n'], axis=0))
