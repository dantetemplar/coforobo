"""Assemble the floating-base H2 MJCF with Dex3-1 hands, stereo cameras and servos."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from . import params, resources


def vector(xyz):
    return " ".join(map(str, xyz))


def mount_eyes(root, urdf):
    """Add head_left/head_right fixed cameras from the H2 URDF camera mount."""
    joint = urdf.find("joint[@name='camera']")
    head = root.find(".//body[@name='head_yaw_link']")
    if joint is None or head is None:
        raise ValueError("Missing H2 head camera mount")
    origin = joint.find("origin")
    if joint.find("parent").get("link") != head.get("name") or not np.allclose(
            np.fromstring(origin.get("rpy"), sep=" "), 0):
        raise ValueError("Unsupported H2 optical mount")
    # Unitree's H2 URDF defines only the +Y mount. Mirror it for the right eye.
    x, y, z = np.fromstring(origin.get("xyz"), sep=" ")
    fovy = np.degrees(2 * np.arctan(params.CAMERA_ROWS / (2 * params.CAMERA_FOCAL)))
    for name, lateral in zip(params.CAMERA_NAMES, (y, -y)):
        # Link +X forward, +Z up. MuJoCo views along local -Z with +Y up.
        ET.SubElement(head, "camera", name=name, mode="fixed", pos=f"{x} {lateral} {z}",
                      xyaxes="0 -1 0 0 0 1", resolution=f"{params.CAMERA_COLS} {params.CAMERA_ROWS}",
                      fovy=str(fovy), ipd="0")


def mount_hand(root, donor, urdf, side):
    """Bolt the articulated Dex3-1 hand to the bare H2 wrist flange."""
    # The stock H2 MJCF combines the wrist and a fixed hand. Use the bare
    # H2 ROS wrist inertia and bolt the articulated hand to the ROS flange.
    wrist_name = f"{side}_wrist_yaw_link"
    wrist = root.find(f".//body[@name='{wrist_name}']")
    inertial = urdf.find(f"link[@name='{wrist_name}']/inertial")
    tensor = inertial.find("inertia").attrib
    wrist.remove(wrist.find("inertial"))
    ET.SubElement(wrist, "inertial", pos=inertial.find("origin").get("xyz"),
                  mass=inertial.find("mass").get("value"),
                  fullinertia=vector(tensor[k] for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
    origin = urdf.find(f"joint[@name='{side}_hand_joint']/origin").get("xyz")
    # The donor palm starts 41.5 mm forward of its wrist frame.
    offset = np.fromstring(origin, sep=" ") - [.0415, 0, 0]
    mount = ET.SubElement(wrist, "body", name=f"{side}_hand_mount", pos=vector(offset),
                          childclass=params.HAND_DONOR_CLASS)
    palm = donor.find(f".//body[@name='{wrist_name}']")
    for child in palm:
        if child.tag == "body" or child.get("mesh") == f"{side}_hand_palm_link":
            mount.append(child)
    # Explicit palm payload estimate; finger inertias come from Menagerie.
    ET.SubElement(mount, "inertial", pos=".084 0 0", mass=".19", diaginertia=".00015 .00024 .00015")


def h2_model(donor=None, *, meshdir=None):
    """Build the floating-base H2 MJCF tree with Dex3-1 hands and stereo cameras.

    ``donor`` is the MuJoCo Menagerie G1-with-hands XML tree; when omitted, the
    bundled copy under ``coforobo_h2/assets/g1`` is used. ``meshdir`` defaults
    to the bundled assets directory so the tree compiles from any location.
    """
    donor = ET.parse(resources.G1_DONOR_XML) if donor is None else donor
    for mesh in donor.getroot().findall("asset/mesh"):
        file = mesh.get("file")
        if not file.startswith("g1/assets/"):
            mesh.set("file", f"g1/assets/{file}")
    tree = ET.parse(resources.H2_MJCF)
    root = tree.getroot()
    root.find("option").set("integrator", "implicitfast")
    root.remove(root.find("sensor"))  # includes the lower joints locked in grind.xml
    pelvis = root.find("worldbody/body[@name='pelvis']")
    pelvis.set("pos", f"0 0 {params.PELVIS_Z}")
    pelvis.remove(pelvis.find("joint[@type='free']"))
    ET.SubElement(pelvis, "freejoint", name="floating_base_joint")
    # Keep collision geometry, hide duplicates of the visual STLs.
    for geom in pelvis.iter("geom"):
        if geom.get("contype") != "0":
            geom.set("group", "3")
    for site in pelvis.iter("site"):
        site.set("group", "5")
    asset = root.find("asset")
    for mesh in asset.findall("mesh"):
        folder = "wrists" if mesh.get("name").endswith("wrist_yaw_link") else "meshes"
        mesh.set("file", f"h2/{folder}/{mesh.get('file')}")
    root.find("default").append(donor.find("default/default[@class='g1']"))
    asset.extend(donor.findall("asset/material"))
    asset.extend(mesh for mesh in donor.findall("asset/mesh") if "_hand_" in mesh.get("file"))
    urdf = ET.parse(resources.H2_URDF)
    mount_eyes(root, urdf)
    contact = ET.SubElement(root, "contact")
    for side in params.HAND_SIDES:
        mount_hand(root, donor, urdf, side)
        # Preserve MuJoCo's parent-child exclusion when the torso is fixed
        # to world in grind.xml. The shoulder bearings overlap the casing.
        ET.SubElement(contact, "exclude", body1="torso_link", body2=f"{side}_shoulder_pitch_link")

    # H2 ships with torque motors. Wrap the joints in simulated position
    # servos, retaining the original effort and angular limits.
    actuators = root.find("actuator")
    for motor in actuators.findall("motor"):
        joint = motor.get("joint")
        gain = "650" if "wrist" in joint else "1500"
        ET.SubElement(actuators, "position", name=joint, joint=joint, kp=gain, dampratio="1",
                      inheritrange="1", forcerange=motor.get("ctrlrange"))
        actuators.remove(motor)
    actuators.extend(a for a in donor.findall("actuator/position") if "_hand_" in a.get("joint"))
    ET.SubElement(ET.SubElement(root, "keyframe"), "key", name="stand")
    root.find("compiler").set("meshdir", str(resources.ASSETS if meshdir is None else meshdir))
    return tree
