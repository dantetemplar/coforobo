"""Scene specification used by the station/portafilter geometry."""


from __future__ import annotations

import mujoco as mj

from coforobo.control.proprio import instrument
from coforobo.scene.pickup import SCENE


def scene_spec(*, moving: bool = False) -> mj.MjSpec:
    spec = instrument(mj.MjSpec.from_file(str(SCENE)))
    if moving:
        spec.body('grinder').mocap = True
    for key, a, b in [('fork', 'basket_base', 'fork'), ('pad', 'finger_pad', 'cap')]:
        spec.add_sensor(name='judge_'+key, type=mj.mjtSensor.mjSENS_CONTACT,
                        objtype=mj.mjtObj.mjOBJ_GEOM, objname=a, reftype=mj.mjtObj.mjOBJ_GEOM,
                        refname=b, intprm=[2, 3, 1])
    return spec


def scene(*, moving: bool = False) -> mj.MjModel:
    return scene_spec(moving=moving).compile()
