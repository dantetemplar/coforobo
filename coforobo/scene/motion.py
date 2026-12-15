"""Plan joint references. Left: DK1 carry + seating. Right: point and press."""


from __future__ import annotations

from collections.abc import Callable, Sequence

import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from coforobo.scene.retarget import ARM, SCENE, TRAJECTORY


def smooth_path(poses: np.ndarray | Sequence[Sequence[float] | np.ndarray]) -> Callable[[float | np.ndarray], np.ndarray]:
    # Space waypoints by joint-space arc length. Pause at both ends, not at
    # each sample of the original 30 Hz recording.
    points = np.asarray(poses, dtype=float)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    t = np.r_[0, np.cumsum(np.maximum(lengths, 1e-5))]
    path = PchipInterpolator(t / t[-1], points)
    return lambda s: path(s * s * (3 - 2 * s))


def ik(model: mj.MjModel, pose: np.ndarray, side: str, body: str, target: np.ndarray,
       rotation: np.ndarray, offset: np.ndarray | None = None, *,
       bounds: np.ndarray | None = None, orientation_weight: float = .03,
       seed_weight: float = .003) -> np.ndarray: 
    data = mj.MjData(model)
    data.qpos[:] = pose
    ids = [model.joint(f"{side}_{name}_joint").id for name in ARM]
    indices = model.jnt_qposadr[ids]
    lower, upper = model.jnt_range[ids].T
    if bounds is not None:
        lower, upper = bounds
    elif side == "right":
        upper[1] = .10  # torso clearance when reaching across the body
    else:
        lower[1] = .08
    link = data.body(body)
    seed = pose[indices]

    def residual(q: np.ndarray) -> np.ndarray:
        data.qpos[indices] = q
        mj.mj_kinematics(model, data)
        rot = link.xmat.reshape(3, 3)
        xyz = link.xpos if offset is None else link.xpos + rot @ offset
        return np.concatenate((xyz - target, orientation_weight * (rot - rotation).ravel(),
                               seed_weight * (q - seed)))

    fit = least_squares(residual, seed, bounds=(lower, upper))
    if not fit.success or np.linalg.norm(fit.fun[:3]) > .0005:
        raise ValueError(f"Unreachable {side} target: {target}")
    data.qpos[indices] = fit.x
    return data.qpos.copy()


def ready_right(model: mj.MjModel, poses: np.ndarray) -> list[int]:
    """Keep the right arm clear of the handle, with index extended."""
    right = [model.joint(f"right_{name}_joint").qposadr[0] for name in ARM]
    poses[..., right] = [.32, -.86, .42, -.80, 1.35, .01, -1.18]
    fingers = {"thumb_1": -.55, "thumb_2": -.4, "middle_0": 1.30, "middle_1": 1.25,
               "index_0": .01, "index_1": .01}
    for joint, angle in fingers.items():
        poses[..., model.joint(f"right_hand_{joint}_joint").qposadr[0]] = angle
    return right


def plan(model: mj.MjModel, source: mj.MjModel | None = None,
         poses: np.ndarray | None = None) -> dict[str, Callable[[float | np.ndarray], np.ndarray]]:
    if source is None:
        source = mj.MjModel.from_xml_path(str(SCENE))
    # Map by joint name, not actuator order. The unpowered slide starts at rest.
    if poses is None:
        with np.load(TRAJECTORY) as archive:
            poses = archive["qpos"]
    carry = np.zeros((len(poses), model.nq))
    for joint_id in model.actuator_trnid[:, 0]:
        joint = model.joint(joint_id)
        carry[:, joint.qposadr[0]] = poses[:, source.joint(joint.name).qposadr[0]]
    right = ready_right(model, carry)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    goal = data.site("dose_target").xpos.copy()
    fork = model.geom("fork")
    base = model.geom("basket_base")
    # Command 1.5 mm of preload against the contact, not a floating pose.
    goal[2] = data.geom("fork").xpos[2] + fork.size[2] + base.size[1] - base.pos[2] - .0015
    seated = ik(model, carry[-1], "left", "basket", goal, np.eye(3))
    above_mat = data.geom("mat").xpos + [0, .010, .143]
    finish = ik(model, carry[0], "left", "basket", above_mat, np.eye(3))
    lift, via = seated.copy(), seated.copy()
    lift[right] = [-.12, -.77, .70, -.84, 1.38, .30, -1.12]
    via[right] = [-.45, -.57, .86, -.74, 1.48, .54, -1.1]
    face = data.site("face").xpos
    normal = data.joint("travel").xaxis
    orientation = Rotation.from_euler("ZYX", [44, 24, 25], degrees=True).as_matrix()
    offset = model.site("fingertip").pos

    def point(seed: np.ndarray, depth: float) -> np.ndarray:
        return ik(model, seed, "right", "right_hand_index_1_link", face + depth * normal,
                  orientation, offset)

    seed = seated.copy()
    seed[right] = [-.57, .01, 1., .01, 1.03, .41, -.72]
    # The rounded pad touches the face before its distal point. Start the
    # slow part of the stroke 5 mm out and stop short of the hard stop.
    contact = point(seed, -.005)
    hover = point(contact, -.035)
    push = point(contact, .0045)
    samples = np.r_[np.arange(0, len(carry) - 1, 15), len(carry) - 1]
    return {
        "insert": smooth_path(carry[samples]),
        "seat": smooth_path([carry[-1], seated]),
        "reach": smooth_path([seated, lift, via, hover, contact]),
        "center": smooth_path([carry[0], finish]),
        "push": smooth_path([contact, push]),
    }
