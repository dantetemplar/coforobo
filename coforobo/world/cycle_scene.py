"""Build the actuated tabletop variant without changing the original DK1 replay."""
import xml.etree.ElementTree as ET

import mujoco as mj

from coforobo.world.retarget import SCENE
from coforobo.world.robot import OUT, PELVIS_Z

CYCLE_SCENE = OUT / "cycle/grind.xml"
ROLLOUT = OUT / "cycle/grind.npz"


def fix_base(root):
    # The reference was measured in the stand pose. Bolt the lower body and
    # waist to that pose instead of teleporting the pelvis on each step.
    pelvis = root.find(".//body[@name='pelvis']")
    pelvis.set("pos", f"0 0 {PELVIS_Z}")
    pelvis.remove(pelvis.find("freejoint"))
    root.remove(root.find("keyframe"))
    actuators = root.find("actuator")
    for body in pelvis.iter("body"):
        joint = body.find("joint")
        if joint is None:
            continue
        name = joint.get("name")
        if any(part in name for part in ("hip", "knee", "ankle", "waist", "head")):
            body.remove(joint)
            actuators.remove(actuators.find(f"position[@joint='{name}']"))


def enable_tool(root):
    basket = root.find(".//body[@name='basket']")
    # Fixed grip, but include a payload and let the basket rest on the fork.
    ET.SubElement(basket, "inertial", pos="-.028 -.028 -.005", mass=".38",
                  diaginertia=".0014 .0014 .0022")
    base, rim, _, _, stem, handle = basket.findall("geom")
    for geom, name in [(base, "basket_base"), (rim, "rim"), (stem, "stem"), (handle, "handle")]:
        geom.attrib.update(name=name, contype="2", conaffinity="0")
    for sign in (-1, 1):
        ET.SubElement(basket, "geom", type="box", size=".008 .004 .0025",
                      pos=f"0 {sign * .038} .005", material="chrome", contype="2", conaffinity="0")
    # Opt out of contact with the grasping fingers only. Bit 1 is the robot,
    # bit 2 is the portafilter. Leave disabled visual meshes out of both.
    for part in root.iter():
        if part.tag not in ("worldbody", "body") or part.get("name", "").startswith("left_hand_"):
            continue
        for geom in part.findall("geom"):
            if geom.get("class") not in ("visual", "equipment") and geom.get("contype", "1") == "1":
                geom.set("conaffinity", "3")
    ET.SubElement(basket, "geom", name="grounds", type="cylinder", size=".032 .001",
                  pos="0 0 .0155", rgba=".235 .105 .043 0", contype="0", conaffinity="0")


def add_switch(root):
    grinder = root.find(".//body[@name='grinder']")
    # The original coarse collision box covered the button's travel. Move its
    # front plane behind the cap, preserving the back plane.
    grinder.find("geom[@name='panel']").attrib.update(pos=".0295 0 .245", size=".0295 .065 .036")
    button = ET.SubElement(grinder, "body", name="button", pos="-.0158 -.0551 .226")
    # The slide is guided by its housing; no contacts with the mounting panel.
    contact = root.find("contact")
    if contact is None:
        contact = ET.SubElement(root, "contact")
    ET.SubElement(contact, "exclude", body1="grinder", body2="button")
    axis = ".92 .392 0"
    ET.SubElement(grinder, "geom", type="cylinder", zaxis=axis, size=".017 .012",
                  pos=".003 -.047 .226", material="graphite", contype="0", conaffinity="0")
    ET.SubElement(button, "joint", name="travel", type="slide", axis=axis, range="0 .008",
                  stiffness="210", damping="3", solreflimit=".006 1")
    ET.SubElement(button, "geom", name="cap", type="cylinder", zaxis=axis, size=".014 .010",
                  mass=".024", rgba="1 .42 .055 1", solref=".006 1", conaffinity="3")
    ET.SubElement(button, "site", name="face", pos="-.0092 -.00392 0", size=".001", rgba="0 0 0 0")
    finger = root.find(".//body[@name='right_hand_index_1_link']")
    finger.find("geom[@class='collision']").attrib.update(name="finger_pad", solref=".006 1")
    ET.SubElement(finger, "site", name="fingertip", pos=".052 -.003 0", size=".001", rgba="0 0 0 0")


def build():
    tree = ET.parse(SCENE)
    root = tree.getroot()
    fix_base(root)
    enable_tool(root)
    add_switch(root)
    ET.indent(tree)
    tree.write(CYCLE_SCENE)
    return mj.MjModel.from_xml_path(str(CYCLE_SCENE))
