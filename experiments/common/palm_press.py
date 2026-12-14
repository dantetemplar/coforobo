"""Privileged native IK for a close palm grasp, force controlled tamp and vertical extraction."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.world.motion import ik, smooth_path
from coforobo.world.pickup_motion import arm_bounds
from experiments.tamping.press_prefix import PressTeacher
from experiments.common.press_cell import Station

OPEN = np.array([0., .26, 0., .85, .28, .85, .28])
WRAP = np.array([0., .20, 0., 1.185, .915, 1.185, .915])


def smooth(block, n):
    return smooth_path(block)(np.linspace(0., 1., n))


class Tamp(PressTeacher):
    horizon = 70000

    def pickup(self, y=36.5, thumb=.012, middle=1.465, index=1.432, pitch=16., yaw_end=25., incline=.115):
        self.execute('approach_tamper', self.plan_reach(y, thumb, middle, index, pitch))
        self.take_tamper()
        self.transfer(yaw_end, incline)

    def plan_reach(self, y, thumb, middle, index, pitch):
        c, m = self.cell, self.model
        self.tcp = np.array([.100, y*.001, 0.])
        self.limits = arm_bounds(m, 'right')
        self.limits[1, 1] = .42  # still inside the H2 shoulder roll limit (.517 rad)
        self.closed = np.array([0., thumb, 0., middle, .58, index, .705])
        self.rot = lambda yaw: Rotation.from_euler('ZXZ', [yaw, -90., pitch], degrees=True).as_matrix()
        self.park = np.r_[c.domain.park, 1.039]
        self.top = self.park+[0, 0, .115]
        seed = self.last.copy()
        seed[38:45] = [-.2, -.25, .84, .5, -1.3, 0, -.1]
        seed[45:52] = OPEN

        def solve(pose, xyz, yaw):
            rot = self.rot(yaw)
            pos = xyz+[0., 0., .065]-rot @ self.tcp
            return ik(m, pose, 'right', 'right_hand_mount', pos, rot, bounds=self.limits,
                      orientation_weight=.1, seed_weight=.0001)

        self.solve = solve
        hand = solve(seed, self.park, 25.)
        lift = [hand]
        for p in np.linspace(self.park, self.top, 31)[1:]:
            lift.append(solve(lift[-1], p, 25.))
        self.lift = np.array(lift)
        above = solve(hand, self.park+[0., 0., .012], 25.)
        self.descend = smooth([*lift[:3:-1], above], 1250)
        return smooth([self.last, lift[-1]], 2400)

    def take_tamper(self):
        above, hand = self.descend[-1], self.lift[0]
        self.execute('descend', self.descend)
        curve = above.copy()
        curve[45:52] = WRAP
        self.execute('curl', smooth([above, curve], 500))
        rest = hand.copy()
        rest[45:52] = WRAP
        self.execute('wrap', smooth([curve, rest], 450))
        self.lift[:, 45:52] = self.closed
        self.execute('grip', smooth([rest, self.lift[0]], 650))
        self.execute('lift', smooth(self.lift, 1300))
        self.check('lift')

    def transfer(self, yaw_end, incline):
        self.plan_transfer(yaw_end, incline)
        self.execute('carry', self.carry)
        self.lower_tamper(yaw_end)

    def plan_transfer(self, yaw_end, incline):
        solve = self.solve
        self.centre = np.r_[self.cell.data.body('basket').xpos[:2], self.top[2]]
        carry = [self.last]
        for u in np.linspace(0., 1., 31)[1:]:
            pose = carry[-1].copy()
            pose[21] = incline*u
            carry.append(solve(pose, self.top+(self.centre-self.top)*u, 25.+(yaw_end-25.)*u))
        self.coordinate_left(carry)
        self.carry = smooth(carry, 1500)

    def lower_tamper(self, yaw_end):
        solve = self.solve
        poses = [self.last]
        for z in np.linspace(self.top[2], 1.079, 26)[1:]:
            poses.append(solve(poses[-1], np.r_[self.centre[:2], z], yaw_end))
        self.vertical = smooth(poses, 1050)
        self.execute('vertical', self.vertical)
        self.check('near')

    def coordinate_left(self, carry):
        """The original one-hand teacher has already released the holder."""

    def check(self, key):
        c = self.cell
        d = c.data
        xyz = d.body('tamper').xpos-d.body('basket').xpos
        print(key, self.tick, 'xyz', (xyz*1000).round(3), 'tilt', d.body('tamper').xmat.reshape(3, 3)[:2, 2].round(4),
              'fingers', c.trace['right_n'][-1].round(2), 'palm', round(c.palm_n, 2),
              'N', c.trace['tool_forces'][-1][2].round(2), 'heel', round(c.trace['heel_n'][-1], 2),
              'base', round(c.trace['base_n'][-1], 2), 'shoulder', d.qpos[38:41].round(3),
              'pelvis', d.qpos[:7].round(3), flush=True)

    def put_back(self):
        self.execute('clear', self.vertical[::-1])
        self.execute('back', self.carry[::-1])
        self.execute('park', smooth(self.lift[::-1], 1450))
        self.check('landed')
        rest = self.last.copy()
        rest[45:52] = WRAP
        self.execute('loosen_tool', smooth([self.last, rest], 650))
        above = self.descend[-1].copy()
        above[45:52] = WRAP
        self.execute('unhook', smooth([rest, above], 450))
        self.execute('open', smooth([above, self.descend[-1]], 500))
        self.execute('retreat', self.descend[::-1])
        self.execute('finish', np.tile(self.last, (500, 1)))

    def press(self, limit=90., relax=.025, tuck=.09, unload=.005, lead=.35, gain=.024):
        m, c = self.model, self.cell
        d, q = c.data, self.last.copy()
        nominal = mj.MjData(m)
        jac = np.empty((6, m.nv))
        hand = m.body('right_hand_mount').id
        self.stages['press'] = self.tick
        heights = []
        velocity = 0.
        force = 0.
        withdrawing = False
        for i in range(8500):
            tool, basket = d.body('tamper'), d.body('basket')
            delta = tool.xpos-basket.xpos
            normal = basket.xmat.reshape(3, 3)[:, 2]
            rot = np.cross(tool.xmat.reshape(3, 3)[:, 2], normal)
            measured = c.trace['tool_forces'][-1][2, 2]
            force += .02*(measured-force)
            q[45:52] = self.closed
            grip_load = np.clip((force-12)/32., 0., 1.)
            q[46] += relax*grip_load
            q[49] += tuck*grip_load
            nominal.qpos[:] = q
            mj.mj_kinematics(m, nominal)
            mj.mj_comPos(m, nominal)
            mj.mj_jac(m, nominal, jac[:3], jac[3:], tool.xpos, hand)
            lateral = -gain*(delta[:2]-normal[:2]*delta[2])
            heights.append(float(delta @ normal))
            if not withdrawing and force > 50. and len(heights) >= 120 and np.ptp(heights[-120:]) < .00006:
                self.check('plateau')
                self.stages['unload'] = self.tick
                withdrawing = True
            if withdrawing:
                rate = -unload if force > 5. else -.014*np.clip((.012-heights[-1])/.003, .05, 1.)
                lateral -= .001*min(velocity, 0.)*lead*np.clip(force/12, 0., 1.)
            else:
                rate = .013*np.clip((limit-measured)/24., 0., 1.)
            velocity += .03*(rate-velocity)
            step = np.r_[np.clip(lateral, -.000016, .000016), -.001*velocity, np.clip(.025*rot, -.00018, .00018)]
            q[38:45] += np.linalg.pinv(jac[:, 37:44]) @ step
            if np.any(q[38:45] < self.limits[0]) or np.any(q[38:45] > self.limits[1]):
                raise ValueError('Arm bound')
            if i%100 == 0:
                self.check('down')
            if measured > 115.:
                raise ValueError('Excess contact load in development run')
            problem = c.step(q.copy())
            if problem:
                raise ValueError(problem)
            if withdrawing and heights[-1] > .009:
                break
        else:
            raise ValueError('No pressure plateau and clearance within travel budget')
        self.last = q
        self.execute('rejoin', smooth([q, self.vertical[-1]], 600))
        self.check('withdrawn')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prefix', type=Path)
    p.add_argument('--seed', type=int, default=831091)
    p.add_argument('--grip', type=float, nargs='+')
    p.add_argument('--press', type=float, nargs='+')
    p.add_argument('--checkpoint', type=Path)
    args = p.parse_args()
    run = Tamp.resume(args.prefix) if args.prefix else Tamp(Station.draw(args.seed))
    if not args.prefix:
        run.prepare()
    try:
        if args.prefix and (args.prefix/'paths.npz').exists():
            with np.load(args.prefix/'paths.npz') as data:
                for name in data.files:
                    setattr(run, name, data[name])
            run.execute('settle', np.tile(run.last, (10, 1)))
        else:
            run.pickup(*(args.grip or []))
        if args.checkpoint:
            run.checkpoint(args.checkpoint)
            with (args.checkpoint/'paths.npz').open('xb') as f:
                np.savez(f, **{k: getattr(run, k) for k in ('vertical', 'closed', 'limits', 'carry', 'lift', 'descend')})
        run.press(*(args.press or []))
        run.put_back()
    finally:
        if run.tick:
            run.check('final')
