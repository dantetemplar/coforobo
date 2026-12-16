"""Bounded Cartesian waypoint editor for the privileged, continuously held H2 teacher."""
from dataclasses import asdict

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from coforobo.audit.tamp_score import assess
from coforobo.env.press_cell import Station
from coforobo.teacher.held_press import PLACE, HeldTamp
from coforobo.util import save

VERSION = 'spatial-1'
GRIP = (36.5, .012, 1.465, 1.432, 16., 55., .115)
PRESS = (90., .025, .09, .005, .35, .024)
SIDES = {'left': (slice(24, 31), slice(23, 30)), 'right': (slice(38, 45), slice(37, 44))}
TCP = {'left': np.array([.094, -.074, 0.]), 'right': np.array([.100, .0365, 0.])}


def record(t, folder, failure, grip, press, clearance, release_holder, placement, *, operator=None):
    c, b = t.cell, t.bed
    folder.mkdir(parents=True, exist_ok=False)
    info = dict(domain=asdict(c.domain), failure=failure, grip=grip, press=press,
                clearance=clearance, return_tick=c.return_tick, stages=t.stages,
                bulk=b.bulk, distribution=t.spread)
    if operator is not None:
        info['operator'] = operator
    save(folder/'initial.json', info)
    w = {k: np.asarray(v[:t.tick]) for k, v in c.trace.items() if v}
    w.update(b.particle_log())
    w.update(fields=np.asarray(c.fields), end_qpos=c.data.qpos, end_qvel=c.data.qvel,
             spill=b.lost, final_surface=b.surface(), density=b.density,
             initial_height=b.initial, loose=b.h, dt=.001)
    with (folder/'world.npz').open('xb') as f:
        np.savez_compressed(f, **w)
    c.controller.save(folder/'telemetry.npz')
    report = assess(w, failure)
    save(folder/'result.json', report)
    print(report)
    return report


def vector(values, bounds):
    a = np.asarray(values, dtype=float)
    if a.shape != (len(bounds),) or not np.isfinite(a).all() or np.any(abs(a) > bounds):
        raise ValueError(f'Expected finite vector with absolute bounds {bounds}')
    return a


def curve(points, transfer=False):
    """Progress is only a way to address knots of an offline teacher proposal."""
    if not 1 <= len(points) <= 3:
        raise ValueError('Specify 1..3 internal knots')
    limits = [1., 9., 9., 12., 1.5, 1.5, 3.] if transfer else [1., 28., 28., 30., 8., 8., 10.]
    rows = [np.zeros(7), *[vector(p, limits) for p in points]]
    if not transfer and rows[-1][0] == 1.:
        vector(rows[-1][1:], [6., 6., 5., 2., 2., 2.])
    else:
        rows.append(np.r_[1., np.zeros(6)])
    knots = np.vstack(rows)
    if np.diff(knots[:, 0]).min() < .14999:
        raise ValueError('Leave at least .15 between knots including endpoints')
    if transfer and np.any(knots[:, 3] < 0.):
        raise ValueError('Do not lower the airborne tamper in transit')
    if not np.any(knots[:, 1:]):
        raise ValueError('No displacement requested')
    return PchipInterpolator(knots[:, 0], knots[:, 1:])


def tcp(data, side, offset):
    hand = data.body(side+'_hand_mount')
    rot = hand.xmat.reshape(3, 3).copy()
    return hand.xpos+rot @ offset, rot


def warp(m, base, side, knots, *, offset=None):
    """IK for translations and rotations about the grasp centre, in station axes.

    Solve a small displacement from each *nominal* knot, not a drift-prone
    accumulated offset. Leave unaffected arm, waist and fingers untouched.
    """
    positions, dofs = SIDES[side]
    offset = TCP[side] if offset is None else offset
    hand = m.body(side+'_hand_mount').id
    scratch = mj.MjData(m)
    jac = np.empty((6, m.nv))
    indices = np.unique(np.rint(np.r_[np.linspace(0, 1, 49), knots.x]*(len(base)-1)).astype(int))
    delta = np.empty((len(indices), 7))
    for i, index in enumerate(indices):
        q = base[index]
        scratch.qpos[:] = q
        mj.mj_kinematics(m, scratch)
        point, rot = tcp(scratch, side, offset)
        a = knots(index/(len(base)-1))
        target = point+.001*a[:3]
        orientation = Rotation.from_rotvec(np.radians(a[3:])).as_matrix() @ rot
        for _ in range(10):
            xyz, r = tcp(scratch, side, offset)
            error = np.r_[target-xyz, Rotation.from_matrix(orientation @ r.T).as_rotvec()]
            if np.linalg.norm(error[:3]) < .000002 and np.linalg.norm(error[3:]) < .00002:
                break
            mj.mj_comPos(m, scratch)
            mj.mj_jac(m, scratch, jac[:3], jac[3:], xyz, hand)
            j = jac[:, dofs]
            dq = j.T @ np.linalg.solve(j @ j.T+1e-6*np.eye(6), error)
            scratch.qpos[positions] += dq
            mj.mj_kinematics(m, scratch)
        else:
            raise ValueError('Unreachable knot: reduce the translation or rotation')
        delta[i] = scratch.qpos[positions]-q[positions]
    out = base.copy()
    out[:, positions] += CubicSpline(indices, delta, bc_type='clamped')(np.arange(len(base)))
    if not np.isfinite(out).all() or np.max(abs(out[:, positions]-base[:, positions])) > .42:
        raise ValueError('Singular arm configuration')
    limits = m.actuator_ctrlrange[positions.start-7:positions.stop-7]
    if np.any(out[:, positions] < limits[:, 0]) or np.any(out[:, positions] > limits[:, 1]):
        raise ValueError('Arm joint limit: reduce the translation or rotation')
    if np.max(abs(np.diff(out[:, positions], axis=0))) > .004:
        raise ValueError('Arm slew limit: use fewer or smaller knots')
    return out


class Spatial(HeldTamp):
    """Agent can steer both approaches and the loaded transfer, then correct from a fresh observation."""
    def __init__(self, seed):
        super().__init__(Station.draw(seed))
        self.stage = 'left'
        self.grip = list(GRIP)
        self.placement = list(PLACE)
        self.pending = self.first[1]
        self.trims = 0
        self.routes = {}

    def plan(self, points):
        if self.stage not in ('left', 'right', 'transfer'):
            raise ValueError('No editable path at this observation')
        if self.stage == 'transfer':
            # Calculate both-arm IK without executing it or modifying the world.
            self.plan_transfer(self.grip[5], self.grip[6])
            return warp(self.model, self.carry, 'right', curve(points, True))
        return warp(self.model, self.pending, self.stage, curve(points))

    def steer(self, points):
        block = self.plan(points)
        key = {'left': 'align', 'right': 'approach_tamper', 'transfer': 'carry'}[self.stage]
        self.routes[key] = dict(points=points, start=self.tick, steps=len(block))
        self.execute(key, block)
        if self.stage == 'transfer':
            self.carry = block
            self.lower_tamper(self.grip[5])
        self.stage = {'left': 'pickup', 'right': 'take', 'transfer': 'press'}[self.stage]
        self.trims = 0

    def trim(self, pose, ms):
        if self.stage not in ('pickup', 'take', 'press') or self.trims >= 2:
            raise ValueError('Correction not available')
        if not 200 <= ms <= 700:
            raise ValueError('Correction duration: 200..700 ms')
        side = 'left' if self.stage == 'pickup' else 'right'
        fine = self.stage == 'press'
        values = vector(pose, [1.5, 1.5, 1., 1., 1., .5] if fine else [8., 8., 8., 3., 3., 4.])
        if not np.any(values):
            raise ValueError('Empty correction')
        offset = TCP[side]
        if fine:
            offset = offset-self.rot(self.grip[5]).T @ [0., 0., .065]
        knots = CubicSpline([0., 1.], [np.zeros(6), values], bc_type='clamped')
        goals = warp(self.model, np.tile(self.last, (ms, 1)), side, knots, offset=offset)
        self.execute(f'correct_{self.stage}_{self.trims}', goals)
        self.trims += 1

    def execute(self, key, goals):
        if key in ('approach', 'descend') and not np.array_equal(self.last, goals[0]):
            # Start at the actual corrected hover, rejoin before finger closure.
            goals = goals.copy()
            u = np.minimum(1., np.arange(len(goals))/(.65*len(goals)))[:, None]
            goals += (1-u*u*(3-2*u))*(self.last-goals[0])
        super().execute(key, goals)

    def hover_error(self, data):
        side = 'left' if self.stage == 'pickup' else 'right'
        d = mj.MjData(self.model)
        d.qpos[:] = self.pending[-1]
        mj.mj_kinematics(self.model, d)
        p, r = tcp(d, side, TCP[side])
        x, rot = tcp(data, side, TCP[side])
        return np.r_[1000*(p-x), Rotation.from_matrix(r @ rot.T).as_rotvec(degrees=True)]

    def advance(self, values):
        if self.stage == 'pickup':
            vector(values, [])
            self.run_to(self.early, 'pickup')
            self.stage = 'grind'
        elif self.stage == 'grind':
            vector(values, [])
            self.run_to(self.early, 'withdraw')
            if not self.cell.returned:
                raise RuntimeError('No stable loaded return')
            self.stage = 'place'
        elif self.stage == 'place':
            v = vector(values, [418., 53., 12., 1.8])
            if v[0] < 412 or v[1] < 47 or v[2] > -8 or abs(v[3]) < 1.4:
                raise ValueError('Expected x=412..418, y=47..53, yaw=-12..-8, |radius|=1.4..1.8')
            self.placement[:3] = [float(v[0]/1000), float(v[1]/1000), float(v[2])]
            self.place(*self.placement, radius=float(v[3]))
            self.cell.support_n = 6.
            self.pending = self.plan_reach(*self.grip[:5])
            self.stage = 'right'
        elif self.stage == 'take':
            yaw, = vector(values, [57.])
            if yaw < 53.:
                raise ValueError('Right carry yaw must be 53..57 degrees')
            self.grip[5] = float(yaw)
            self.take_tamper()
            self.stage = 'transfer'
        elif self.stage == 'press':
            vector(values, [])
            self.press(*PRESS)
            self.put_back()
            self.stage = 'done'
        else:
            raise ValueError('Supply a spatial path, not advance')
        self.trims = 0

    def record_episode(self, path, source):
        path.mkdir(parents=True, exist_ok=False)
        failure = self.error or (None if self.stage == 'done' else 'Incomplete operator session')
        return record(self, path, failure, self.grip, PRESS, False, False, self.placement,
                      operator=dict(version=VERSION, source=source, actions=self.actions, routes=self.routes))
