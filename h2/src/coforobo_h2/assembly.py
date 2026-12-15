"""Assemble the floating-base H2 MJCF with Dex3-1 hands, stereo cameras and servos."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from . import drives, params, resources


def vector(xyz: Iterable[object]) -> str:
    return " ".join(map(str, xyz))


def _need(element: ET.Element[str] | None, what: str) -> ET.Element[str]:
    if element is None:
        raise ValueError(f'Missing {what}')
    return element


def _attr(element: ET.Element[str], name: str, what: str) -> str:
    value = element.get(name)
    if value is None:
        raise ValueError(f'Missing {what}')
    return value


def _floats(text: str | None, what: str) -> np.ndarray:
    if text is None:
        raise ValueError(f'Missing {what}')
    return np.array([float(v) for v in text.split()], dtype=float)


def mount_eyes(root: ET.Element[str], urdf: ET.ElementTree[ET.Element[str]]) -> None:
    """Add head_left/head_right fixed cameras from the H2 URDF camera mount."""
    joint = _need(urdf.find("joint[@name='camera']"), 'H2 camera joint')
    head = _need(root.find(".//body[@name='head_yaw_link']"), 'H2 head link')
    origin = _need(joint.find("origin"), 'H2 camera origin')
    parent = _need(joint.find("parent"), 'H2 camera parent')
    if parent.get("link") != head.get("name") or not np.allclose(
            _floats(origin.get("rpy"), 'camera rpy'), 0):
        raise ValueError("Unsupported H2 optical mount")
    # Unitree's H2 URDF defines only the +Y mount. Mirror it for the right eye.
    x, y, z = _floats(origin.get("xyz"), 'camera xyz')
    fovy = np.degrees(2 * np.arctan(params.CAMERA_ROWS / (2 * params.CAMERA_FOCAL)))
    for name, lateral in zip(params.CAMERA_NAMES, (y, -y)):
        # Link +X forward, +Z up. MuJoCo views along local -Z with +Y up.
        ET.SubElement(head, "camera", name=name, mode="fixed", pos=f"{x} {lateral} {z}",
                      xyaxes="0 -1 0 0 0 1", resolution=f"{params.CAMERA_COLS} {params.CAMERA_ROWS}",
                      fovy=str(fovy), ipd="0")


def mount_hand(root: ET.Element[str], donor: ET.ElementTree[ET.Element[str]],
               urdf: ET.ElementTree[ET.Element[str]], side: str) -> None:
    """Bolt the articulated Dex3-1 hand to the bare H2 wrist flange."""
    # The stock H2 MJCF combines the wrist and a fixed hand. Use the bare
    # H2 ROS wrist inertia and bolt the articulated hand to the ROS flange.
    wrist_name = f"{side}_wrist_yaw_link"
    wrist = _need(root.find(f".//body[@name='{wrist_name}']"), 'wrist body')
    inertial = _need(urdf.find(f"link[@name='{wrist_name}']/inertial"), 'wrist inertial')
    tensor = _need(inertial.find("inertia"), 'wrist inertia').attrib
    wrist.remove(_need(wrist.find("inertial"), 'wrist inertial child'))
    origin_el = _need(inertial.find("origin"), 'wrist inertial origin')
    mass_el = _need(inertial.find("mass"), 'wrist mass')
    ET.SubElement(wrist, "inertial", pos=_attr(origin_el, "xyz", "inertial origin"),
                  mass=_attr(mass_el, "value", "inertial mass"),
                  fullinertia=vector(tensor[k] for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
    origin = _need(urdf.find(f"joint[@name='{side}_hand_joint']/origin"), 'hand joint origin').get("xyz")
    # The donor palm starts 41.5 mm forward of its wrist frame.
    offset = _floats(origin, 'hand joint xyz') - [.0415, 0, 0]
    mount = ET.SubElement(wrist, "body", name=f"{side}_hand_mount", pos=vector(offset.tolist()),
                          childclass=params.HAND_DONOR_CLASS)
    palm = _need(donor.find(f".//body[@name='{wrist_name}']"), 'donor palm')
    for child in palm:
        if child.tag == "body" or child.get("mesh") == f"{side}_hand_palm_link":
            mount.append(child)
    # Explicit palm payload estimate; finger inertias come from Menagerie.
    ET.SubElement(mount, "inertial", pos=".084 0 0", mass=".19", diaginertia=".00015 .00024 .00015")


def h2_model(donor: ET.ElementTree[ET.Element[str]] | None = None, *,
             meshdir: str | Path | None = None) -> ET.ElementTree[ET.Element[str]]:
    """Build the floating-base H2 MJCF tree with Dex3-1 hands and stereo cameras.

    ``donor`` is the MuJoCo Menagerie G1-with-hands XML tree; when omitted, the
    bundled copy under ``coforobo_h2/assets/g1`` is used. ``meshdir`` defaults
    to the bundled assets directory so the tree compiles from any location.
    """
    donor_tree: ET.ElementTree[ET.Element[str]] = (
        ET.parse(resources.G1_DONOR_XML) if donor is None else donor)
    donor_root = donor_tree.getroot()
    for mesh in donor_root.findall("asset/mesh"):
        file = mesh.get("file")
        if file is None:
            continue
        if not file.startswith("g1/assets/"):
            mesh.set("file", f"g1/assets/{file}")
    tree: ET.ElementTree[ET.Element[str]] = ET.parse(resources.H2_MJCF)
    root = tree.getroot()
    _need(root.find("option"), 'model option').set("integrator", "implicitfast")
    root.remove(_need(root.find("sensor"), 'model sensor'))  # includes the lower joints locked in grind.xml
    pelvis = _need(root.find("worldbody/body[@name='pelvis']"), 'pelvis body')
    pelvis.set("pos", f"0 0 {params.PELVIS_Z}")
    pelvis.remove(_need(pelvis.find("joint[@type='free']"), 'pelvis free joint'))
    ET.SubElement(pelvis, "freejoint", name="floating_base_joint")
    # Keep collision geometry, hide duplicates of the visual STLs.
    for geom in pelvis.iter("geom"):
        if geom.get("contype") != "0":
            geom.set("group", "3")
    for site in pelvis.iter("site"):
        site.set("group", "5")
    asset = _need(root.find("asset"), 'model asset')
    for mesh in asset.findall("mesh"):
        name = mesh.get("name")
        folder = "wrists" if name is not None and name.endswith("wrist_yaw_link") else "meshes"
        mesh.set("file", f"h2/{folder}/{mesh.get('file')}")
    _need(root.find("default"), 'model default').append(
        _need(donor_root.find("default/default[@class='g1']"), 'donor class'))
    asset.extend(donor_root.findall("asset/material"))
    asset.extend(mesh for mesh in donor_root.findall("asset/mesh") if "_hand_" in (mesh.get("file") or ""))
    urdf: ET.ElementTree[ET.Element[str]] = ET.parse(resources.H2_URDF)
    mount_eyes(root, urdf)
    contact = ET.SubElement(root, "contact")
    for side in params.HAND_SIDES:
        mount_hand(root, donor_tree, urdf, side)
        # Preserve MuJoCo's parent-child exclusion when the torso is fixed
        # to world in grind.xml. The shoulder bearings overlap the casing.
        ET.SubElement(contact, "exclude", body1="torso_link", body2=f"{side}_shoulder_pitch_link")

    # H2 ships with torque motors. Wrap the joints in simulated position
    # servos, retaining the original effort and angular limits.
    actuators = _need(root.find("actuator"), 'model actuator')
    for motor in actuators.findall("motor"):
        joint = motor.get("joint")
        if joint is None:
            raise ValueError('Motor without joint')
        p = drives.params(joint)
        if p is None:
            raise ValueError(f'No official drive parameters for {joint}')
        ET.SubElement(actuators, "position", name=joint, joint=joint,
                      kp=str(p["kp"]), kv=str(p["kd"]),
                      inheritrange="1", forcerange=_attr(motor, "ctrlrange", "motor range"))
        actuators.remove(motor)
    actuators.extend(a for a in donor_root.findall("actuator/position")
                     if "_hand_" in (a.get("joint") or ""))
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="stand")
    _need(root.find("compiler"), 'model compiler').set(
        "meshdir", str(resources.ASSETS if meshdir is None else meshdir))
    return tree
