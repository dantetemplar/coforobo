"""Overhand pickup and bimanual dosing references for the floating H2."""


from __future__ import annotations

from collections.abc import Callable, Sequence

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from coforobo.scene.motion import ik, ready_right, smooth_path
from coforobo.scene.retarget import ARM, TRAJECTORY

# Left hand in XML order: thumb (three joints), middle and index (two each).
OPEN = [0, -.20, 0, -1.34, -.16, -1.34, -.16]
TOUCH = [0, .09, .05, -1.57, -.075, -1.57, -.075]
PINCH = [0, .129, .065, -1.57, -.097, -1.57, -.097]
FINGERS = ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
HANDLE_HEIGHT = .008


def filtered(poses: np.ndarray | list[np.ndarray], sigma: float) -> CubicSpline:
    # Smooth joint-space corners: a sudden reversal can unload the fork.
    t = np.linspace(0, 1, 501)
    q = gaussian_filter1d(smooth_path(poses)(t), sigma, axis=0, mode="nearest")
    q[0], q[-1] = poses[0], poses[-1]
    return CubicSpline(t, q)


def arm_bounds(model: mj.MjModel, side: str) -> np.ndarray:
    ids = [model.joint(f"{side}_{name}_joint").id for name in ARM]
    limits = model.jnt_range[ids].copy()
    if side == "left":
        limits[1, 0] = .025
        limits[5] = [-.55, .55]
    else:
        limits[1, 1] = .095
        limits += [.01, -.01]
    return limits.T


def arm_ids(model: mj.MjModel) -> list[int]:
    return [model.joint(f"left_{name}_joint").qposadr[0] for name in ARM]


def home_pose(model: mj.MjModel) -> np.ndarray:
    home = model.qpos0.copy()
    ready_right(model, home)
    left = arm_ids(model)
    fingers = [model.joint(f"left_hand_{name}_joint").qposadr[0] for name in FINGERS]
    home[left] = [-.23, .06, -.8, .54, 1.38, -.01, .14]
    home[fingers] = OPEN
    return home


def wrist_pose(model: mj.MjModel, seed: np.ndarray, center: np.ndarray | Sequence[float], yaw: float) -> np.ndarray:
    # Align the gap between the three pads with the handle 120 mm from
    # the basket. This is a wrist target, not a constraint on the tool.
    orientation = Rotation.from_euler("ZXY", [yaw, 107, -90], degrees=True).as_matrix()
    along = Rotation.from_euler("z", yaw, degrees=True).apply([.12, 0, -HANDLE_HEIGHT])
    wrist = np.asarray(center) - along - orientation @ [.094, -.074, 0]
    return ik(model, seed, "left", "left_hand_mount", wrist, orientation,
              bounds=arm_bounds(model, "left"), orientation_weight=.06, seed_weight=.001)


def expert_approach(model: mj.MjModel) -> np.ndarray:
    # Only the privileged teacher reads the object's pose. The visual
    # policy instead supplies 26 x 7 predicted arm waypoints.
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    holder = data.body("basket")
    origin = holder.xpos.copy()
    direction = holder.xmat.reshape(3, 3) @ [1., 1., 0.]
    start_yaw = np.degrees(np.arctan2(direction[1], direction[0]))
    approach = [wrist_pose(model, home_pose(model), origin, start_yaw)]
    for z in np.linspace(.005, .125, 25):
        approach.append(wrist_pose(model, approach[-1], origin + [0, 0, z], start_yaw))
    return np.stack(approach)[:, arm_ids(model)]


def pickup_plan(model: mj.MjModel, waypoints: np.ndarray | None = None, *,
                lift_only: bool = False) -> dict[str, Callable[[float | np.ndarray], np.ndarray]]:
    if waypoints is None:
        waypoints = expert_approach(model)
    home = home_pose(model)
    fingers = [model.joint(f"left_hand_{name}_joint").qposadr[0] for name in FINGERS]
    approach = np.tile(home, (26, 1))
    approach[:, arm_ids(model)] = waypoints
    touch = approach[0].copy()
    touch[fingers] = TOUCH
    raise_arm = approach.copy()
    raise_arm[:, fingers] = PINCH
    paths = {
        "approach": smooth_path(approach[::-1]),
        "close": smooth_path([approach[0], touch]),
        "grasp": smooth_path([touch, raise_arm[0]]),
        "pickup": smooth_path(raise_arm),
    }
    if lift_only:
        return paths
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    right = ready_right(model, home)

    # Turn the handle toward the operator as the basket approaches the fork,
    # leaving a corridor for the other hand. Keep the basket level throughout.
    carry = [raise_arm[-1]]
    with np.load(TRAJECTORY) as demonstration:
        for pt in demonstration["target_xyz"][::10]:
            yaw = 45 - 25 * np.clip((pt[1] - .08) / .17, 0., 1.)
            height = .001 * np.clip((pt[1] - .1) / .14, 0., 1.)
            carry.append(wrist_pose(model, carry[-1], pt + [0, 0, height], yaw))
    target = data.site("dose_target").xpos
    carry.append(wrist_pose(model, carry[-1], target + [0, 0, .001], 20))
    seat = wrist_pose(model, carry[-1], target - [0, 0, .003], 20)

    # Approach the side of the button, rather than crossing the occupied palm.
    face = data.site("face").xpos
    axis = data.joint("travel").xaxis
    point = Rotation.from_euler("ZYX", [85, 24, 15], degrees=True).as_matrix()
    limits_r = arm_bounds(model, "right")

    def aim(seed: np.ndarray, xyz: np.ndarray) -> np.ndarray:
        return ik(model, seed, "right", "right_hand_index_1_link", xyz, point,
                  model.site("fingertip").pos, bounds=limits_r)

    seed = seat.copy()
    seed[right] = [-.57, .01, 1., .01, 1.03, .41, -.72]
    push = aim(seed, face + .0036 * axis)
    hover = aim(push, face + [-.005, -.07, .025])
    contact = aim(push, face - .009 * axis)
    via1, via2 = seat.copy(), seat.copy()
    via1[right] = [-.12, -.77, .70, -.84, 1.38, .30, -1.12]
    via2[right] = [-.45, -.57, .86, -.74, 1.48, .54, -1.10]
    return {
        **paths,
        "insert": filtered(carry, 6),
        "seat": smooth_path([carry[-1], seat]),
        "reach": filtered([seat, via1, via2, hover, contact], 8),
        "push": smooth_path([contact, push]),
    }
