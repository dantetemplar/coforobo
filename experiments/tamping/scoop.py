"""Offline H2 teacher probe: two fingers under the handle, thumb above. Not a policy fallback."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.world.grind import CycleError
from coforobo.world.motion import ik, smooth_path
from coforobo.world.pickup import PickupCycle, SCENE
from coforobo.world.pickup_bc import park, place
from coforobo.world.pickup_motion import (FINGERS, HANDLE_HEIGHT, PINCH, TOUCH, TRAJECTORY, arm_bounds,
                           arm_ids, filtered, home_pose, pickup_plan)
from experiments.common.demo import reset_scene


def clearance(model):
    """Flat palm under horizontal sleeve: compare real collision mesh span with available gap."""
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    hand = d.body('left_hand_mount')
    gid, = np.flatnonzero((model.geom_bodyid == hand.id) & (model.geom_contype != 0))
    mesh = model.mesh(model.geom_dataid[gid])
    start = mesh.vertadr.item()
    v = model.mesh_vert[start:start+mesh.vertnum.item()]
    local = v @ d.geom(gid).xmat.reshape(3, 3).T @ hand.xmat.reshape(3, 3)
    gap = d.geom('handle').xpos[2]-model.geom('handle').size[0]-d.geom('mat').xpos[2]-model.geom('mat').size[2]
    return dict(gap_mm=float(1000*gap), palm_thickness_mm=float(1000*np.ptp(local[:, 1])))


def plan(model, pose, roll):
    # Privileged IK labels only: there is no connection between wrist and free tool.
    fingers = [model.joint(f'left_hand_{n}_joint').qposadr.item() for n in FINGERS]
    arm = arm_ids(model)
    origin = model.qpos0[model.joint('portafilter').qposadr.item():][:3].copy()
    yaw = pose[2]
    lateral = Rotation.from_euler('z', yaw, degrees=True).apply([0., 1., 0.])

    def solve(seed, center, angle):
        rotation = Rotation.from_euler('ZXY', [angle, roll, -90], degrees=True).as_matrix()
        along = Rotation.from_euler('z', angle, degrees=True).apply([.12, 0, -HANDLE_HEIGHT])
        wrist = center-along-rotation @ [.094, -.074, 0.]
        return ik(model, seed, 'left', 'left_hand_mount', wrist, rotation,
                  bounds=arm_bounds(model, 'left'), orientation_weight=.06, seed_weight=.0003)

    seed = home_pose(model)
    # Narrow the opening before descending so the tips clear the mat.
    seed[fingers] = [0, -.12, 0, -1.52, -.107, -1.52, -.107]
    approach = [solve(seed, origin, yaw)]
    lift = [approach[0].copy()]
    lift[0][fingers] = PINCH
    for h in np.linspace(.005, .125, 25):
        raised = origin+[0., 0., h]
        # A long diagonal would exceed the shoulder range at high handle yaw.
        side = .020*np.tanh(.75*h/.020)
        approach.append(solve(approach[-1], raised-lateral*side, yaw))
        lift.append(solve(lift[-1], raised, yaw))
    touch = approach[0].copy()
    touch[fingers] = TOUCH
    carry = [lift[-1]]
    with np.load(TRAJECTORY) as demonstration:
        for point in demonstration['target_xyz'][::10]:
            angle = 45 - 25*np.clip((point[1]-.08)/.17, 0., 1.)
            height = .001*np.clip((point[1]-.1)/.14, 0., 1.)
            carry.append(solve(carry[-1], point+[0., 0., height], angle))
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    target = data.site('dose_target').xpos
    carry.append(solve(carry[-1], target+[0., 0., .001], 20))
    seat = solve(carry[-1], target-[0., 0., .003], 20)
    # Reuse only the right arm approach / press. It may not change the new grip.
    stock = pickup_plan(model, np.stack(lift)[:, arm])

    def right(key):
        def path(t):
            q = stock[key](t).copy()
            q[..., arm] = seat[arm]
            return q
        return path

    return dict(align=smooth_path([park(model), approach[-1]]), approach=smooth_path(approach[::-1]),
                close=smooth_path([approach[0], touch]), grasp=smooth_path([touch, lift[0]]),
                pickup=smooth_path(lift), insert=filtered(carry, 6), seat=smooth_path([carry[-1], seat]),
                reach=right('reach'), push=right('push'))


def support(model, data):
    """Contact heights relative to handle axis: negative means below it, in mm."""
    handle = data.geom('handle')
    axis = handle.xmat.reshape(3, 3)[:, 2]
    heights = []
    for finger in ('thumb_2', 'middle_1', 'index_1'):
        body = model.body('left_hand_'+finger+'_link').id
        points = []
        for contact in data.contact:
            if handle.id in contact.geom and body in model.geom_bodyid[contact.geom]:
                delta = contact.pos-handle.xpos
                points.append(1000*(delta-axis*(delta @ axis))[2])
        if not points:
            raise ValueError('Missing physical finger contact')
        heights.append(float(np.mean(points)))
    return heights


def run(folder, seed, roll):
    folder.mkdir(parents=True, exist_ok=False)
    model = mj.MjModel.from_xml_path(str(SCENE))
    pose = reset_scene(seed)
    place(model, pose[:3])
    report = dict(seed=seed, scene=pose.tolist(), roll=roll, teacher=True, approach='smooth20', **clearance(model))
    cycle = None
    try:
        cycle = PickupCycle(model, plan(model, pose, roll), initial_path='align')
        cycle.move('align', 2.)
        cycle.grasp()
        cycle.raise_holder()
        report['thumb_middle_index_mm'] = support(model, cycle.data)
        report['lift_mm'] = float(1000*(cycle.trace['basket_xyz'][-1][2]-cycle.floor_z))
        thumb, middle, index = report['thumb_middle_index_mm']
        if not (thumb > 0 and max(middle, index) < 0 and report['lift_mm'] > 110.):
            raise CycleError('Missing underside support')
        cycle.transport()
        report.update(dose=cycle.dose, travel_mm=1000*max(cycle.trace['travel']),
                      final_grip_N=cycle.trace['grip_n'][-1].tolist())
        if cycle.dose != 1. or not 4 <= report['travel_mm'] <= 8:
            raise CycleError('Incomplete dose or invalid button stroke')
    except (ValueError, CycleError) as error:
        report['failure'] = str(error)
    report['completed'] = 'failure' not in report
    if cycle is not None:
        with (folder/'world.npz').open('xb') as f:
            np.savez_compressed(f, **cycle.trace, truth=pose, grinder_xy=pose[3:], dt=cycle.dt,
                                interrupted=not report['completed'])
    with (folder/'result.json').open('x') as out:
        json.dump(report, out, indent=2, allow_nan=False)
    print(report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--folder', type=Path, required=True)
    parser.add_argument('--roll', type=float, default=125.)
    args = parser.parse_args()
    if not run(args.folder, args.seed, args.roll)['completed']:
        raise SystemExit(1)
