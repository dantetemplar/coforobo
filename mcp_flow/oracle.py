"""Privileged simulator state for the teacher MCP, never a student observation.

All coordinates are station millimetres in the right-handed frame (+X forward,
+Y left, +Z up). Mat, tool, grinder and robot poses are read from a temporary
MjData copy so oracle calls cannot perturb the live solver or its sensors.
"""
from __future__ import annotations

from typing import Any

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from coforobo.scene.tools import portafilter as pf

OBJECT_BODIES = {'world', 'grinder', 'button', 'basket', 'tamper'}


def _xyz(values: Any) -> list[float]:
    return np.asarray(values, dtype=float).round(3).tolist()


def _pose(data: mj.MjData, name: str) -> dict[str, Any]:
    body = data.body(name)
    rotation = body.xmat.reshape(3, 3).copy()
    return dict(position_mm=_xyz(body.xpos * 1000),
                yaw_pitch_roll_deg=np.asarray(
                    Rotation.from_matrix(rotation).as_euler('ZYX', degrees=True)).round(3).tolist(),
                R_station_from_body=rotation.round(6).tolist())


def oracle_state(run: Any) -> dict[str, Any]:
    """Exact poses and joint state at the current branch/tick."""
    model = run.model
    data = mj.MjData(model)
    data.qpos[:] = run.cell.data.qpos
    data.qvel[:] = run.cell.data.qvel
    mj.mj_forward(model, data)

    mat = data.geom('mat')
    mat_pos = mat.xpos * 1000
    mat_half = model.geom('mat').size * 1000
    mat_top = _xyz(mat_pos + [0., 0., mat_half[2]])
    mat_rotation = mat.xmat.reshape(3, 3).copy()

    # Meaningful portafilter frame: local +X points from the handle end to the basket.
    local = Rotation.from_euler('z', np.arctan2(-pf.ALONG[1], -pf.ALONG[0])).as_matrix()
    basket_pose = _pose(data, 'basket')
    basket_R = data.body('basket').xmat.reshape(3, 3) @ local
    basket_angles = Rotation.from_matrix(basket_R).as_euler('ZYX', degrees=True)
    basket_axis = basket_R[:, 2]
    portafilter = dict(
        position_mm=basket_pose['position_mm'],
        yaw_pitch_roll_deg=basket_angles.round(3).tolist(),
        R_station_from_object=basket_R.round(6).tolist(),
        basket_axis_station=_xyz(basket_axis),
        tilt_deg=round(float(np.degrees(np.arccos(np.clip(basket_axis[2], -1., 1.)))), 3),
        basket_base_center_mm=_xyz(data.geom('basket_base').xpos * 1000),
        handle_direction_xy_deg=round(float(np.degrees(np.arctan2(basket_R[1, 0], basket_R[0, 0]))), 3),
    )

    tamper_R = data.body('tamper').xmat.reshape(3, 3)
    tamper_axis = tamper_R[:, 2]
    tamper = dict(
        **_pose(data, 'tamper'),
        base_center_mm=_xyz(data.geom('tamper_base').xpos * 1000),
        knob_center_mm=_xyz(data.geom('tamper_knob').xpos * 1000),
        axis_station=_xyz(tamper_axis),
        tilt_deg=round(float(np.degrees(np.arccos(np.clip(tamper_axis[2], -1., 1.)))), 3),
    )

    travel_joint = model.joint('travel')
    travel_adr = travel_joint.qposadr.item()
    travel_axis = data.joint('travel').xaxis.copy()
    grinder = dict(
        **_pose(data, 'grinder'),
        fork_front_mm=_xyz(data.geom('fork').xpos * 1000),
        fork_back_mm=_xyz(data.geom('fork_b').xpos * 1000),
        spout_mm=_xyz(data.geom('spout').xpos * 1000),
        outlet_mm=_xyz(data.geom('outlet').xpos * 1000),
        lamp_mm=_xyz(data.geom('run_lamp').xpos * 1000),
        button=dict(
            **_pose(data, 'button'),
            cap_center_mm=_xyz(data.geom('cap').xpos * 1000),
            face_mm=_xyz(data.site('face').xpos * 1000),
            travel_axis_station=_xyz(travel_axis),
            travel_mm=round(float(data.qpos[travel_adr] * 1000), 3),
            travel_range_mm=[0.0, 8.0],
        ),
    )

    joint_ids = [int(model.actuator_trnid[i, 0]) for i in range(model.nu)]
    joint_order = [model.joint(jid).name for jid in joint_ids]
    joint_adr = [model.jnt_qposadr[jid].item() for jid in joint_ids]
    limits = [model.jnt_range[jid].round(6).tolist() for jid in joint_ids]
    actual_q = run.cell.data.qpos[:52].copy()
    command_q = run.robot_q[:52].copy()
    links = {}
    for i in range(model.nbody):
        name = model.body(i).name
        if name and name not in OBJECT_BODIES:
            links[name] = _xyz(data.body(name).xpos * 1000)
    left_tcp, left_rot = run._fk('left', actual_q)
    right_tcp, right_rot = run._fk('right', actual_q)
    command_left, _ = run._fk('left', command_q)
    command_right, _ = run._fk('right', command_q)
    robot = dict(
        joint_order=joint_order,
        joints_rad=np.asarray(run.cell.data.qpos[joint_adr]).round(6).tolist(),
        joints_command_rad=np.asarray(run.robot_q[joint_adr]).round(6).tolist(),
        joint_limits_rad=limits,
        links_mm=links,
        tcp_actual_left_mm=_xyz(left_tcp * 1000),
        tcp_actual_right_mm=_xyz(right_tcp * 1000),
        R_actual_left=np.asarray(left_rot).round(5).tolist(),
        R_actual_right=np.asarray(right_rot).round(5).tolist(),
        tcp_command_left_mm=_xyz(command_left * 1000),
        tcp_command_right_mm=_xyz(command_right * 1000),
        head_pitch_deg=round(float(np.degrees(run.cell.data.qpos[model.joint('head_pitch_joint').qposadr.item()])), 3),
        head_yaw_deg=round(float(np.degrees(run.cell.data.qpos[model.joint('head_yaw_joint').qposadr.item()])), 3),
    )
    return dict(
        seed=run.seed, tick=run.tick, branch=run.branch,
        frame='station_mm (+X forward, +Y left, +Z up)',
        mat=dict(
            origin_mm=mat_top,
            top_z_mm=mat_top[2],
            half_size_mm=_xyz(mat_half),
            bounds_xy_mm=[_xyz(mat_pos[:2] - mat_half[:2]), _xyz(mat_pos[:2] + mat_half[:2])],
            R_station_from_mat=mat_rotation.round(6).tolist(),
        ),
        portafilter=portafilter,
        tamper=tamper,
        grinder=grinder,
        robot=robot,
    )
