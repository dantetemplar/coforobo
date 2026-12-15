"""Kinematic object-space retargeting. No dynamics or hardware commands."""


from __future__ import annotations

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from coforobo.paths import OUT
from coforobo.perception.track import FPS, carry_frames, track
from coforobo.scene.robot import assemble

SCENE = OUT / "cycle/scene.xml"
TRAJECTORY = OUT / "cycle/carry.npz"
# Local Z runs through the two fingers, along the handle. Choose an ergonomic
# diagonal grasp for the articulated hand; the source camera does not measure 3D orientation.
GRASP = Rotation.from_euler("ZXY", [45, -72, 90], degrees=True)
WRIST = "left_hand_mount"
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")


def make_scene() -> mj.MjModel:
    OUT.mkdir(parents=True, exist_ok=True)
    robot = assemble()
    wrist = robot.find(f".//body[@name='{WRIST}']")
    if wrist is None:
        raise ValueError(f"Missing wrist body {WRIST}")
    # Rigidly attach a lightweight visual portafilter. Origin = basket centre.
    quat = np.roll(GRASP.inv().as_quat(), 1)
    tool = ET.SubElement(wrist, "body", name="basket", pos=".119 -.04 .120",
                         quat=" ".join(map(str, quat)))
    for pos, size, material in [
        ("0 0 -.009", ".035 .017", "steel"), ("0 0 .009", ".039 .003", "steel"),
        ("0 0 .012", ".033 .001", "rubber"), ("0 0 .013", ".029 .001", "steel")
    ]:
        ET.SubElement(tool, "geom", type="cylinder", pos=pos, size=size, material=material)
    axis = GRASP.apply([0, 0, -1])
    for start, end, radius, material in [(.03, .09, .009, "steel"), (.075, .18, .014, "rubber")]:
        endpoints = np.concatenate((start * axis, end * axis))
        ET.SubElement(tool, "geom", type="capsule", size=str(radius), material=material,
                      fromto=" ".join(map(str, endpoints)))
    for geom in tool:
        geom.attrib.update(contype="0", conaffinity="0", density="0")
    ET.indent(robot)
    robot.write(SCENE)
    return mj.MjModel.from_xml_path(str(SCENE))


def map_to_station(uv: np.ndarray, target: np.ndarray) -> np.ndarray:
    # Weak-perspective, horizontal workspace prior: image up = robot forward,
    # image left = robot left. Register the observed finish to the dispenser.
    delta = uv[-1] - uv
    return target + np.column_stack((delta[:, 1] * .001, delta[:, 0] * .00105, np.zeros(len(uv))))


def solve(model: mj.MjModel, goals: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = mj.MjData(model)
    mj.mj_resetDataKeyframe(model, data, 0)
    data.joint("right_shoulder_pitch_joint").qpos[:] = .15
    data.joint("right_shoulder_roll_joint").qpos[:] = -.23
    data.joint("right_elbow_joint").qpos[:] = 1.28
    # Menagerie's stand pose puts this unused thumb slightly outside its limit.
    data.joint("right_hand_thumb_1_joint").qpos[:] = -.5
    ids = [model.joint(f"left_{name}_joint").id for name in ARM]
    indices = model.jnt_qposadr[ids]
    lower, upper = model.jnt_range[ids].T
    # Reserve tracking margin for the narrower H2 wrist during withdrawal.
    lower += .015
    upper -= .015
    lower[1] = .08  # keep the elbow clear of the torso
    previous = np.array([0., .25, -.6, .4, -1.8, .4, .4])
    for finger in ("middle", "index"):
        data.joint(f"left_hand_{finger}_0_joint").qpos[:] = -1.2
        data.joint(f"left_hand_{finger}_1_joint").qpos[:] = -1.45
    data.joint("left_hand_thumb_1_joint").qpos[:] = .35
    data.joint("left_hand_thumb_2_joint").qpos[:] = .95
    basket = data.body("basket")
    upright = np.eye(3).ravel()
    poses, actual, tilt = [], [], []

    def residual(q: np.ndarray, goal: np.ndarray, prior: np.ndarray) -> np.ndarray:
        data.qpos[indices] = q
        mj.mj_kinematics(model, data)
        return np.concatenate((basket.xpos - goal, .05 * (basket.xmat - upright), .003 * (q - prior)))

    for goal in goals:
        fit = least_squares(residual, previous, args=(goal, previous), bounds=(lower, upper), max_nfev=60)
        # Numerical Jacobians leave the model at a perturbed pose. Restore the solution.
        residual(fit.x, goal, previous)
        previous = fit.x
        poses.append(data.qpos.copy())
        actual.append(basket.xpos.copy())
        tilt.append(Rotation.from_matrix(basket.xmat.reshape(3, 3)).magnitude())
    return np.array(poses), np.array(actual), np.degrees(tilt)


def main() -> None:
    frames = carry_frames()
    uv, drift = track(frames)
    model = make_scene()
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    goals = map_to_station(uv, data.site("dose_target").xpos)
    qpos, actual, angle = solve(model, goals)
    error = np.linalg.norm(actual - goals, axis=1) * 1000
    print(f"Frames {frames[0]}–{frames[-1]} ({len(frames)}), max anchor drift {drift.max():.2f} px")
    print(f"IK error mean/max {error.mean():.3f}/{error.max():.3f} mm, max rotation {angle.max():.2f} deg")
    if not np.isfinite(qpos).all() or error.max() > 2 or angle.max() > 3:
        raise ValueError("IK outside tolerance")
    np.savez_compressed(TRAJECTORY, frame=frames, fps=FPS, uv=uv, drift_px=drift, qpos=qpos,
                        target_xyz=goals, basket_xyz=actual, angle_deg=angle)
    print(TRAJECTORY)
