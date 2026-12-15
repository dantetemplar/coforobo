"""Build H2 MuJoCo models with the official drive table applied."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj

from . import drives


def _apply(path: str | Path | None = None) -> mj.MjSpec:
    if path is None:
        from . import assembly

        tree = assembly.h2_model()
        return mj.MjSpec.from_string(ET.tostring(tree.getroot(), encoding="unicode"))
    return mj.MjSpec.from_file(str(Path(path)))


def spec(path: str | Path | None = None) -> mj.MjSpec:
    """Load an H2 MJCF and apply the official Unitree drive table to body joints.

    With no path, assemble the bundled H2 + Dex3-1 hands + stereo cameras.
    """
    result = _apply(path)
    drives.apply_spec(result)
    return result


def load(path: str | Path | None = None) -> mj.MjModel:
    """Compile an H2 MJCF with the official drive table applied."""
    return spec(path).compile()


def pd_gains(path: str | Path) -> tuple[dict[str, float], dict[str, float]]:
    """Per-joint (stiffness, damping): official table for body joints, XML for Dex3 hands.

    wbc-mjlab's tracking-params exporter expects an explicit gain per joint even
    when MuJoCo infers damping from ``dampratio`` in the XML.
    """
    m = mj.MjModel.from_xml_path(str(Path(path)))
    names = [m.joint(j).name for j in m.actuator_trnid[:, 0]]
    stiffness = dict(zip(names, m.actuator_gainprm[:, 0].tolist()))
    damping = dict(zip(names, (-m.actuator_biasprm[:, 2]).tolist()))
    for name in names:
        p = drives.params(name)
        if p is not None:
            stiffness[name] = p['kp']
            damping[name] = p['kd']
    return stiffness, damping
