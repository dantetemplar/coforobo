"""Robot and station assembly for the H2 barista scene."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from coforobo_h2 import assembly
from coforobo_h2 import params as h2

RISE = .30
PELVIS_Z = h2.PELVIS_Z
vector = assembly.vector


def h2_model(donor: ET.ElementTree[ET.Element[str]] | None = None) -> ET.ElementTree[ET.Element[str]]:
    return assembly.h2_model(donor, meshdir="../../data")


def assemble() -> ET.ElementTree[ET.Element[str]]:
    robot = h2_model()
    station = ET.parse(Path(__file__).resolve().parent / "station.xml")
    world = station.find("worldbody")
    if world is None:
        raise ValueError("Missing station worldbody")
    for node in world:
        if node.get("type") == "plane" or node.tag == "light":
            continue
        pos_text = node.get("pos")
        if pos_text is None:
            continue
        pos = np.array([float(v) for v in pos_text.split()])
        pos[2] += RISE
        if node.get("name") == "cabinet":  # extend down to the floor
            size_text = node.get("size")
            if size_text is None:
                raise ValueError("Missing cabinet size")
            size = np.array([float(v) for v in size_text.split()])
            size[2] += RISE / 2
            node.set("size", vector(size))
            pos[2] -= RISE / 2
        node.set("pos", vector(pos))
    robot.getroot().extend(station.getroot())
    return robot
