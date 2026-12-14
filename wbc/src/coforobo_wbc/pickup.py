"""Export the physical pickup demonstration to an independent WBC task."""
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from . import HOLDER_XML, OUT, PICK_CLIP, PICK_XML, ROBOT_XML
from .prepare import convert


def main():
    # Use the same meshes, servo settings and fingertip contact names as the
    # demonstration. Replace—not duplicate—the old fixed-grip kinematic tree.
    source = ET.parse(OUT / "pickup.xml")
    robot = ET.parse(ROBOT_XML)
    for tag in ("worldbody", "actuator"):
        robot.getroot().remove(robot.find(tag))
        robot.getroot().append(source.find(tag))
    robot.find("compiler").set("meshdir", "../data")
    robot.write(PICK_XML)
    holder = ET.Element("mujoco", model="portafilter")
    ET.SubElement(holder, "asset").extend(source.findall("asset/material"))
    ET.SubElement(holder, "worldbody").append(source.find(".//body[@name='basket']"))
    ET.indent(holder)
    ET.ElementTree(holder).write(HOLDER_XML)
    tool = mj.MjModel.from_xml_path(str(HOLDER_XML))
    model = mj.MjModel.from_xml_path(str(PICK_XML))
    if tool.nq != 7 or tool.nu or model.nu != 45 or model.nq != 52:
        raise ValueError("Invalid H2 / independent tool articulation")
    teacher = mj.MjModel.from_xml_path(str(OUT / "pickup.xml"))
    with np.load(OUT / "pickup/pickup.npz") as log:
        convert(model, teacher, log, PICK_CLIP)


if __name__ == "__main__":
    main()
