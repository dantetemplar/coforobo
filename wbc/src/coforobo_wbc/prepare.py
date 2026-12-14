"""Turn the MuJoCo teacher's measured cycle into a whole-body WBC reference."""
import copy
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from . import CLIP, FPS, OUT, ROBOT_XML, STATION_XML


def write_models():
    # The dynamic teacher contains contact details but no leg/waist/head joints.
    # Restore them and the floating base from the same H2's kinematic scene.
    source = ET.parse(OUT / "cycle/scene.xml").getroot()
    teacher = ET.parse(OUT / "cycle/grind.xml").getroot()
    if source.get("model") != "H2" or teacher.get("model") != "H2":
        raise ValueError("Regenerate the teacher for Unitree H2 before exporting")
    robot = ET.Element("mujoco", model="H2-Coffee")
    station = ET.Element("mujoco", model="Coffee-Station")
    body, fixtures = teacher.findall("worldbody")
    for link in body.iter("body"):
        full = source.find(f".//body[@name='{link.get('name')}']")
        if full is not None and link.find("joint") is None:
            link.extend(full.findall("freejoint") + full.findall("joint"))
    # Native residual actions and corresponding XML actuators must both use
    # joint order. In the source the head and fingers have a different order.
    actuators = ET.Element("actuator")
    for link in body.iter("body"):
        joint = link.find("joint")
        if joint is None:
            continue
        name = joint.get("name")
        actuators.append(source.find(f"actuator/position[@joint='{name}']"))
    defaults, equipment = teacher.findall("default")
    assets, materials = teacher.findall("asset")
    # Preserve the teacher's lights/floor for offscreen playback, but with
    # the same free base and 45 joints as the two-entity mjlab scene.
    teacher.remove(teacher.find("actuator"))
    teacher.append(actuators)
    ET.indent(teacher)
    ET.ElementTree(teacher).write(OUT / "wbc/wbc_replay.xml")
    assets.extend(materials.findall("material"))
    robot_compiler = copy.deepcopy(teacher.find("compiler"))
    robot_compiler.set("meshdir", "../../data")
    station_compiler = copy.deepcopy(teacher.find("compiler"))
    station_compiler.set("meshdir", "../data")
    robot.extend([robot_compiler, defaults, assets, body, actuators])
    ET.SubElement(ET.SubElement(robot, "sensor"), "gyro", name="imu_ang_vel", site="imu")
    # Keep all station bodies together so the slide is not a policy action.
    # mjlab supplies the ground plane and lighting.
    station.extend([station_compiler, equipment, materials])
    materials.remove(materials.find("texture[@type='skybox']"))
    table = ET.SubElement(ET.SubElement(station, "worldbody"), "body", name="worktop")
    table.extend(part for part in fixtures if part.tag != "light" and part.get("type") != "plane")
    for root, path in [(robot, ROBOT_XML), (station, STATION_XML)]:
        contact = ET.SubElement(root, "contact")
        bodies = {b.get("name") for b in root.iter("body")}
        contact.extend(ex for ex in teacher.findall("contact/exclude") if ex.get("body1") in bodies)
        ET.indent(root)
        ET.ElementTree(root).write(path)


def convert(model, teacher, log, output=CLIP):
    # Copy only robot coordinates; neither the passive switch nor the free
    # holder belongs to the policy's joint targets.
    names = [teacher.joint(i).name for i in teacher.actuator_trnid[:, 0]]
    src = [teacher.joint(n).id for n in names]
    dst = [model.joint(n).id for n in names]
    dt = float(log["dt"])
    frames = np.rint(np.arange(0, len(log["qpos"]) - .5, 1 / (dt * FPS))).astype(int)
    q = np.tile(model.qpos0, (len(frames), 1))
    v = np.zeros((len(frames), model.nv))
    q[:, model.jnt_qposadr[dst]] = log["qpos"][frames][:, teacher.jnt_qposadr[src]]
    v[:, model.jnt_dofadr[dst]] = log["qvel"][frames][:, teacher.jnt_dofadr[src]]
    extra = {}
    if "grip_n" in log:
        q[:, :7] = log["qpos"][frames, :7]
        v[:, :6] = log["qvel"][frames, :6]
        start = teacher.joint("portafilter").qposadr[0]
        holder = log["qpos"][frames, start:start+7]
        np.testing.assert_allclose(holder[:, :3], log["basket_xyz"][frames], atol=1e-7)
        extra = dict(holder_pose=holder, grip_n=log["grip_n"][frames], mat_n=log["mat_n"][frames])
    data = mj.MjData(model)
    # WBC indexes the entire entity (not just the tracking subset), without world.
    shape = (len(frames), model.nbody - 1)
    pos = np.empty((*shape, 3))
    quat = np.empty((*shape, 4))
    twist = np.empty((*shape, 6))
    for i in range(len(frames)):
        data.qpos[:] = q[i]
        data.qvel[:] = v[i]
        mj.mj_forward(model, data)
        pos[i], quat[i] = data.xpos[1:], data.xquat[1:]
        for b in range(1, model.nbody):
            mj.mj_objectVelocity(model, data, mj.mjtObj.mjOBJ_XBODY, b, twist[i, b-1], 0)
    if not extra:
        np.testing.assert_allclose(pos[:, model.body("basket").id - 1], log["basket_xyz"][frames], atol=1e-5)
    arrays = dict(joint_pos=q[:, 7:], joint_vel=v[:, 6:], body_pos_w=pos, body_quat_w=quat,
                  body_lin_vel_w=twist[:, :, 3:], body_ang_vel_w=twist[:, :, :3])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, fps=[FPS], **{k: a.astype(np.float32) for k, a in arrays.items()},
                        body_names=[model.body(i).name for i in range(1, model.nbody)],
                        joint_names=[model.joint(i).name for i in range(1, model.njnt)],
                        phase=log["phase"][frames], travel=log["travel"][frames], dose=log["dose"][frames],
                        fork_n=log["fork_n"][frames], **extra)
    print(f"{output}: {len(frames)} frames at {FPS} Hz, {model.nu} joints, {model.nbody-1} bodies")


def main():
    write_models()
    robot = mj.MjModel.from_xml_path(str(ROBOT_XML))
    station = mj.MjModel.from_xml_path(str(STATION_XML))
    np.testing.assert_array_equal(robot.actuator_trnid[:, 0], np.arange(1, robot.njnt))
    if station.nq != 1 or station.nu or robot.nu != 45:
        raise ValueError("Expected a 45-DoF H2 and one unactuated switch")
    teacher = mj.MjModel.from_xml_path(str(OUT / "cycle/grind.xml"))
    with np.load(OUT / "cycle/grind.npz") as log:
        convert(robot, teacher, log)
