"""Robot and station assembly for the H2 and the original G1 reference."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from coforobo_h2 import assembly, params as h2
from coforobo.world.fetch import ROBOT, XML

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "out" if ROBOT == "h2" else ROOT / "out/g1"
RISE = .30 if ROBOT == "h2" else 0.
PELVIS_Z = h2.PELVIS_Z if ROBOT == "h2" else .79
vector = assembly.vector


def h2_model(donor=None):
    return assembly.h2_model(donor, meshdir="../../data")


def assemble():
    if ROBOT == "h2":
        robot = h2_model()
    else:
        robot = ET.parse(XML)
        for mesh in robot.findall("asset/mesh"):
            mesh.set("file", "g1/assets/" + mesh.attrib["file"])
        robot.find("compiler").set("meshdir", "../../../data")
    station = ET.parse(Path(__file__).resolve().parent / "station.xml")
    for node in station.find("worldbody"):
        if node.get("type") == "plane" or node.tag == "light":
            continue
        pos = np.fromstring(node.get("pos"), sep=" ")
        pos[2] += RISE
        if node.get("name") == "cabinet":  # extend down to the floor
            size = np.fromstring(node.get("size"), sep=" ")
            size[2] += RISE / 2
            node.set("size", vector(size))
            pos[2] -= RISE / 2
        node.set("pos", vector(pos))
    robot.getroot().extend(station.getroot())
    return robot
