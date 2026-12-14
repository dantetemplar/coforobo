"""One-hand hook -> turn -> palm transfer experiment. Offline IK only; no policy fallback."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial.transform import Rotation

from coforobo.world.h2_servo import Servo
from coforobo.world.motion import ik, smooth_path
from coforobo.world.pickup import SCENE
from coforobo.world.pickup_bc import place
from coforobo.world.pickup_motion import FINGERS, HANDLE_HEIGHT, arm_bounds, arm_ids, home_pose
from experiments.common.demo import reset_scene
from experiments.common.dex3 import Dex3Skin

# Candidate finger *commands* from search on a reduced hand model. The real test
# below integrates the whole floating H2 and the free tool from the mat at 1 kHz.
CURL = np.array([
    [0, .160554886, .418918458, -1.417543277, -.354531379, -1.388182715, -.328228734],
    [0, .181075925, .767374196, -1.188717464, -.819035230, -1.203435072, -.995159578],
    [0, .131394216, 1.175676445, -1.037765478, -1.182773171, -1.185301430, -.910236003],
    [0, .132303956, 1.613934963, -1.157407530, -1.290393452, -1.204882362, -1.286705657],
])


def poses(model, pose, turn_deg=-58.):
    """Approach sideways, with index toward the basket. Wrist targets, not tool poses."""
    fingers = [model.joint(f'left_hand_{n}_joint').qposadr.item() for n in FINGERS]
    yaw = pose[2]
    center = model.qpos0[model.joint('portafilter').qposadr.item():][:3]
    contact = center+Rotation.from_euler('z', yaw, degrees=True).apply([-.106, 0., HANDLE_HEIGHT])
    hand = np.array([.100, -.072, 0.])

    def solve(seed, angle, point, offset):
        rotation = Rotation.from_euler('ZXY', [yaw, angle, 90], degrees=True).as_matrix()
        return ik(model, seed, 'left', 'left_hand_mount', point-rotation@offset, rotation,
                  bounds=arm_bounds(model, 'left'), orientation_weight=.11, seed_weight=.0001)

    seed = home_pose(model)
    seed[arm_ids(model)] = [-.28, .2, -.95, .32, -1.9, -.05, 1.07]
    seed[fingers] = [0., .05, .05, -1.497, 0., -1.497, 0.]
    approach = [solve(seed, 5., contact, hand)]
    side = Rotation.from_euler('ZXY', [yaw, 5., 90], degrees=True).as_matrix()[:, 1]
    for u in np.linspace(0, 1, 25)[1:]:
        approach.append(solve(approach[-1], 5., contact+side*u*.044+[0, 0, u*.002], hand))
    closed = approach[0].copy()
    closed[fingers] = [0., .182, .221, -1.519, -.032, -1.509, -.018]
    lift = [closed]
    for u in np.linspace(0, 1, 31)[1:]:
        lift.append(solve(lift[-1], 5.-42.*u, contact+[0., 0., .100*u], hand))
    turn = [lift[-1]]
    for u in np.linspace(0, 1, 33)[1:]:
        offset = (1.-u)*hand+u*np.array([.094, -.032, 0.])
        turn.append(solve(turn[-1], -37.+u*(turn_deg+37.), contact+[0., 0., .100+.037*u], offset))
    curve = CubicSpline(np.linspace(0, 1, len(turn)), turn)
    return fingers, approach[-1], turn[-1], [
        (smooth_path(approach[::-1]), 1200), (smooth_path([approach[0], closed]), 400),
        (lambda _: closed, 250), (smooth_path(lift), 1200), (lambda _: lift[-1], 300),
        (lambda u: curve(u*u*(3.-2.*u)), 1000), (lambda _: turn[-1], 100)]


def trajectory(model, pose, curl=CURL, turn=-58., scale=1.35, hold_ms=1500, squeeze=True):
    fingers, start, end, paths = poses(model, pose, turn)
    t = np.array([0, 140, 270, 440, 620, 905])*scale
    spline = PchipInterpolator(t, np.vstack([end[fingers], curl, curl[-1]]))
    commands = [np.stack([path(i/n) for i in range(1, n+1)]) for path, n in paths]
    post = np.tile(end, (int(round(t[-2]))+hold_ms, 1))
    post[:, fingers] = spline(np.minimum(np.arange(1, len(post)+1), t[-1]))
    commands.append(post)
    if squeeze:
        closed = post[-1].copy()
        closed[fingers[2]] += .015
        closed[fingers[4]] -= .100
        grip = smooth_path([post[-1], closed])
        commands.extend([grip(np.linspace(1/350, 1, 350)), np.tile(closed, (hold_ms, 1))])
    return start, np.vstack(commands), sum(n for _, n in paths)


class Judge:
    """Keep contacts with sleeve, heel, metal stem and rim separate. No feedback to the controller."""
    def __init__(self, m):
        self.basket = m.body('basket').id
        self.palm = m.body('left_hand_mount').id
        self.sole = {m.body(f'{s}_ankle_pitch_link').id for s in ('left', 'right')}
        self.skin = Dex3Skin(m)
        self.other = set()
        self.wrench = np.zeros(6)
        self.names = [m.body(i).name for i in range(m.nbody)]

    def sample(self, m, d):
        loads = np.zeros(4)  # thumb, middle, index, palm
        palm_force = np.zeros(3)
        palm_handle = palm_other = mat = 0.
        for i, c in enumerate(d.contact):
            a, b = c.geom
            first, second = m.geom_bodyid[a], m.geom_bodyid[b]
            if (first in self.sole and m.geom_type[b] == mj.mjtGeom.mjGEOM_PLANE or
                    second in self.sole and m.geom_type[a] == mj.mjtGeom.mjGEOM_PLANE):
                continue
            mj.mj_contactForce(m, d, i, self.wrench)
            if self.basket not in (first, second):
                self.other.add(tuple(m.geom(g).name or self.names[m.geom_bodyid[g]] for g in c.geom))
                continue
            obj, link, sign = (a, b, -1) if first == self.basket else (b, a, 1)
            part = m.geom(obj).name
            body = m.geom_bodyid[link]
            if m.geom(link).name == 'mat':
                mat += self.wrench[0]
            elif body == self.palm:
                if part == 'handle':
                    palm_handle += self.wrench[0]
                    palm_force += sign*c.frame.reshape(3, 3).T@self.wrench[:3]
                else:
                    palm_other += self.wrench[0]
                loads[3] += self.wrench[0]
            elif self.names[body].startswith('left_hand_'):
                digit = self.names[body].split('_')[2]
                loads[('thumb', 'middle', 'index').index(digit)] += self.wrench[0]
            else:
                self.other.add((part, m.geom(link).name or self.names[body]))
        h = d.body('left_hand_mount')
        local = h.xmat.reshape(3, 3).T@(d.geom('handle').xpos-h.xpos)
        tilt = np.degrees(np.arccos(np.clip(d.body('basket').xmat[8], -1, 1)))
        return dict(load_N=loads, palm_sleeve_N=palm_handle, palm_other_N=palm_other, mat_N=mat,
                    palm_xyz_N=palm_force, palm_up=-h.xmat[7], local_mm=1000*local, tilt_deg=tilt,
                    tactile=self.skin.sample(d)[0], basket_xyz=d.body('basket').xpos.copy())


def longest(mask):
    changes = np.diff(np.r_[0, mask.astype(int), 0])
    return int(np.max(np.flatnonzero(changes == -1)-np.flatnonzero(changes == 1), initial=0))


def score(w, start, other):
    height = (w['basket_xyz'][:, 2]-w['basket_xyz'][0, 2])*1000
    air = (w['mat_N'] < .1) & (height > 10.)
    loaded = (w['palm_sleeve_N'] > .5) & (w['palm_up'] > .5) & air
    gaps = air & (w['load_N'].sum(1) < .1)
    end = slice(-1000, None)
    fingers = air[:start] & (w['load_N'][:start, :3].min(1) > .5) & (w['load_N'][:start, 3] < .1)
    hook = bool(fingers.any() and height[:start][fingers].max() > 80.)
    on_palm = bool(loaded[end].all() and w['palm_xyz_N'][end, 2].mean() > 0 and not other)
    return dict(hooked=hook, palm_supported=on_palm, continuous_transfer=bool(hook and on_palm and not gaps.any()),
                three_fingers_end=bool((w['load_N'][end, :3] > .5).all()),
                mean_digits_N=w['load_N'][end, :3].mean(0).tolist(),
                light_or_gapped_ms=int(gaps.sum()), max_gap_ms=longest(gaps),
                no_contact_ms=int((air & (w['load_N'].sum(1) == 0)).sum()),
                unexpected_contacts=sorted(other), final_lift_mm=float(height[-1]),
                palm_mean_N=float(w['palm_sleeve_N'][end].mean()), palm_peak_N=float(w['palm_sleeve_N'].max()),
                vertical_palm_mean_N=float(w['palm_xyz_N'][end, 2].mean()),
                palm_taxels_N=float(w['tactile'][end, 21:].sum(1).mean()),
                palm_up_cos=float(w['palm_up'][end].mean()), max_digit_N=float(w['load_N'][:, :3].max()),
                final_tilt_deg=float(w['tilt_deg'][-1]), final_spread_mm=float(1000*np.ptp(w['basket_xyz'][end], 0).max()))


def simulate(folder, seed, scale, turn, curl=CURL, *, squeeze=True):
    folder.mkdir(parents=True, exist_ok=False)
    model = mj.MjModel.from_xml_path(str(SCENE))
    if model.opt.timestep != .001 or model.neq or model.nmocap or not np.isclose(model.body('basket').mass[0], .38):
        raise ValueError('Expected free 380 g tool in unchanged scene')
    pose = reset_scene(seed)
    place(model, pose[:3])
    start, path, boundary = trajectory(model, pose, curl, turn, scale, squeeze=squeeze)
    data = mj.MjData(model)
    servo, judge = Servo(model), Judge(model)
    data.qpos[servo.pos] = last = start[servo.pos]
    rows = []
    for target in path:
        mj.mj_step1(model, data)
        desired = target[servo.pos]
        cmd = servo.command(desired, (desired-last)*1000, data.qpos[:52], data.qvel[:51], data.qfrc_bias[:51])
        data.ctrl[:] = np.clip(cmd, *model.actuator_ctrlrange.T)
        last = desired
        row = dict(qpos=data.qpos.copy(), ctrl=data.ctrl.copy())
        mj.mj_step2(model, data)
        if data.warning.number.any() or not np.isfinite(data.qpos).all():
            raise FloatingPointError('Unstable simulation')
        rows.append(dict(**row, **judge.sample(model, data)))
    log = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    result = dict(seed=seed, scale=scale, turn=turn, teacher=True, squeeze=squeeze, curl_start_ms=boundary,
                  **score(log, boundary, judge.other))
    with (folder/'world.npz').open('xb') as f:
        np.savez_compressed(f, **log, truth=pose, curl=curl, dt=model.opt.timestep)
    with (folder/'result.json').open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    print(result, flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=713842)
    p.add_argument('--scale', type=float, default=1.35)
    p.add_argument('--no-squeeze', action='store_true')
    p.add_argument('--turn', type=float, default=-58.)
    p.add_argument('--folder', type=Path, required=True)
    args = p.parse_args()
    if not .5 <= args.scale <= 3. or not -100 <= args.turn <= -20:
        p.error('Invalid trajectory scale or angle')
    simulate(args.folder, args.seed, args.scale, args.turn, squeeze=not args.no_squeeze)
