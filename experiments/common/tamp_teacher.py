"""Privileged IK demonstration generator for the extended task. Not a learned actor."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.world.motion import ik, smooth_path
from coforobo.world.pickup_bc import approach_from_park
from coforobo.world.pickup_motion import arm_bounds, pickup_plan
from experiments.common.tamp_scene import PARK


def grind_paths(model, left=None, *, paths=None):
    if paths is None:
        paths = approach_from_park(model, pickup_plan(model))
    for key, ms, reverse, wait in [
        ('align', 1600, False, 0), ('approach', 1600, False, 0), ('close', 550, False, 0),
        ('grasp', 400, False, 250), ('pickup', 1500, False, 250), ('insert', 5000, False, 250),
        ('seat', 500, False, 500), ('reach', 2600, False, 0), ('push', 700, False, 250),
        ('push', 600, True, 250), ('reach', 2600, True, 0), ('seat', 500, True, 500),
        ('insert', 5000, True, 2800), ('pickup', 1750, True, 450)]:
        u = np.linspace(int(reverse), 1-int(reverse), ms)
        q = paths[key](u)
        q[:, 22] = .82
        # Calibrated closure for the tapered wood grip instead of the old capsule.
        if left is not None:
            if key in ('close', 'grasp'):
                start = paths['close'](0.)[31:38]
                v = (u*ms + (550 if key == 'grasp' else 0))/950.
                q[:, 31:38] = start+(v*v*(3.-2.*v))[:, None]*(left[3:]-start)
            elif key not in ('align', 'approach'):
                q[:, 31:38] = left[3:]
        elif key == 'grasp':
            q[:, [32, 35, 37]] += (u*u*(3-2*u))[:, None]*[.015, -.018, -.018]
        elif key not in ('align', 'approach', 'close'):
            q[:, [32, 35, 37]] = [.144, -.115, -.115]
        name = {'insert': 'withdraw', 'pickup': 'lower', 'seat': 'remove', 'push': 'release',
                'reach': 'retract'}[key] if reverse else key
        yield name, np.vstack([q, np.tile(q[-1], (wait, 1))])


def supported(model, data, blocks):
    """Teacher only: take up heel clearance with the wrist before touching the coffee."""
    correction = None
    for name, block in blocks:
        if name == 'vertical':
            basket = data.body('basket')
            heel = basket.xpos + basket.xmat.reshape(3, 3) @ [-.175/np.sqrt(2), -.175/np.sqrt(2), -.026]
            mat_top = data.geom('mat').xpos[2]+model.geom('mat').size[2]
            # The low-level compliant wrist backs off as load rises. Reserve
            # another 1 mm of target travel when the heel is above the mat.
            gap = heel[2]-mat_top
            dz = np.clip(gap+.00019 + .001*np.clip(gap/.0002, 0., 1.), 0., .00165)
            if dz > 0:
                nominal = mj.MjData(model)
                nominal.qpos[:] = block[0]
                mj.mj_kinematics(model, nominal)
                wrist = nominal.body('left_hand_mount')
                pose = ik(model, block[0], 'left', 'left_hand_mount', wrist.xpos-[0, 0, dz],
                          wrist.xmat.reshape(3, 3), bounds=arm_bounds(model, 'left'),
                          orientation_weight=.1, seed_weight=.0001)
                correction = pose[24:31]-block[0, 24:31]
        if correction is not None:
            block = block.copy()
            u = np.linspace(0., 1., len(block))[:, None] if name == 'vertical' else 1.
            block[:, 24:31] += u*u*(3-2*u)*correction
        yield name, block


def tamp_paths(model, start, data, *, deeper=False, right=None, parking=PARK, preload_xy=(.001, .00085)):
    center = data.body('basket').xpos[:2].copy()
    # Oppose thumb and fingers around the wooden knob, TCP 65 mm above the foot.
    orient = Rotation.from_euler('ZXZ', [35, -90, 12], degrees=True).as_matrix()
    seed = start.copy()
    seed[38:45] = [-.2, -.25, .84, .5, -1.3, 0, -.1]
    if right is None:
        seed[45:52] = [0, .13, 0, 1.36, .1, 1.36, .1]
        closed = np.array([0, -.06, -.13, 1.57, .065, 1.57, .065])
        tcp = np.array([.097, .062, 0.])
    else:
        from experiments.common.tool_rig import RIGHT_OPEN
        seed[45:52] = RIGHT_OPEN
        closed, tcp = right[3:], right[:3]*.001

    def solve(q, point, rotation=orient):
        return ik(model, q, 'right', 'right_hand_mount', point+[0, 0, .065], rotation,
                  offset=tcp, bounds=arm_bounds(model, 'right'),
                  orientation_weight=.1, seed_weight=.0001)

    def line(q, begin, end):
        poses = [q]
        for p in np.linspace(begin, end, 26)[1:]:
            poses.append(solve(poses[-1], p, orient))
        return np.array(poses)

    def path(poses, ms):
        return smooth_path(poses)(np.linspace(0, 1, ms))

    park = np.r_[parking, 1.039]
    high = np.r_[parking, 1.164]
    hand = solve(seed, park)
    lift = line(hand, park, high)
    yield 'approach_tamper', path([start, lift[-1]], 2400)
    yield 'descend', path(lift[::-1], 1250)
    grip = hand.copy()
    grip[45:52] = closed
    yield 'grip_tamper', path([hand, grip], 500)
    lift[:, 45:52] = closed
    yield 'lift_tamper', path(lift, 1300)
    above = np.r_[center+[.001, -.00025], high[2]]
    if deeper:
        # Rotate about the vertical during transport to clear the left wrist at depth.
        original = orient
        carry = [lift[-1]]
        for u in np.linspace(0, 1, 26)[1:]:
            orient = Rotation.from_euler('z', 6*u, degrees=True).as_matrix() @ original
            carry.append(solve(carry[-1], high+u*(above-high), orient))
        carry = np.array(carry)
    else:
        carry = line(lift[-1], high, above)
    yield 'center', path(carry, 1300)
    near = np.r_[above[:2], 1.088]
    approach = line(carry[-1], above, near)
    yield 'vertical', path(approach, 1050)
    # One privileged alignment observation before contact. Correct tilt about the
    # tamping face, not the wrist. Compensate measured lateral arm compliance
    # during loading; keep the approach and withdrawal normal to the coffee.
    basket, tool = data.body('basket'), data.body('tamper')
    error = basket.xpos[:2]-tool.xpos[:2]
    normal = np.cross(tool.xmat.reshape(3, 3)[:, 2], basket.xmat.reshape(3, 3)[:, 2])
    load = [approach[-1]]
    for u in np.linspace(0, 1.45 if deeper else 1., 59 if deeper else 41)[1:]:
        lead = min(1., u/.32)
        preload = np.clip((u-.58)/.57 if deeper else (u-.39)/.41, 0., 1.)
        adjust = Rotation.from_rotvec(lead*normal + preload*np.deg2rad([-.15, .235, 0.])).as_matrix()
        shift = lead*error - preload*np.array(preload_xy)
        pose = near+np.r_[shift, -.0112*u] + (adjust-np.eye(3)) @ [0., 0., .065]
        load.append(solve(load[-1], pose, adjust @ orient))
    load = np.array(load)
    if deeper:
        # Caller chooses when to reverse this spatial path, not a timed tamp.
        yield 'stroke', load
    else:
        yield 'press', path(load, 850)
        yield 'hold', np.tile(load[-1], (350, 1))
        yield 'unload', path(load[::-1], 800)
    yield 'clear', path(approach[::-1], 1000)
    yield 'back', path(carry[::-1], 1300)
    yield 'park', path(lift[::-1], 1500)
    yield 'open', path([grip, hand], 600)
    lift[:, 45:52] = hand[45:52]
    yield 'retreat', path(lift, 1250)
    yield 'finish', np.tile(lift[-1], (500, 1))
