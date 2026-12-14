"""Export the registered WBC task for native CPU training under a second solver."""
import os
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from coforobo_wbc import PICK_TASK
from mjlab.scene import Scene
from mjlab.tasks.registry import load_env_cfg

from experiments.common.policy import OUT, ROOT

SCENE = OUT / 'common/pickup_wbc.xml'


def export(path: Path):
    cfg = load_env_cfg(PICK_TASK, play=True)
    spec = Scene(cfg.scene, device='cpu').spec
    cfg.sim.mujoco.apply(SimpleNamespace(opt=spec.option))
    doc = ET.fromstring(spec.to_xml())
    # MjSpec's attached defaults include an empty anonymous class and a
    # self-nested station/main. Flatten those redundant wrappers for MJCF.
    for parent in doc.iter('default'):
        for child in parent.findall('default'):
            if child.get('class') == parent.get('class'):
                parent.remove(child)
                parent.extend(child)
    doc.find('compiler').set('meshdir', str(ROOT / 'data'))
    restored = mj.MjModel.from_xml_string(ET.tostring(doc, encoding='unicode'))
    original = spec.compile()
    for key in ('qpos0', 'body_mass', 'dof_armature', 'geom_size', 'geom_friction',
                'actuator_gainprm', 'actuator_biasprm', 'sensor_intprm', 'jnt_qposadr'):
        np.testing.assert_allclose(getattr(restored, key), getattr(original, key), atol=1e-6, rtol=1e-5,
                                   err_msg=key)
    doc.find('compiler').set('meshdir', os.path.relpath(ROOT / 'data', path.parent))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        ET.ElementTree(doc).write(f, encoding='utf-8')


if __name__ == '__main__':
    export(SCENE)
    print(SCENE)
