"""Re-simulate archived controls and 25 ms impulses for offline supervision."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.night.audit_stream import setup
from coforobo.world.pickup import SCENE
from experiments.common.dex3 import Dex3Skin
from experiments.common.estimator import StandingH2
from experiments.common.fusion import FOLDER, features
from experiments.common.policy import OUT
from experiments.common.proprio import SensorBus, instrument

SOURCES = {'demo': OUT.parent/'night/demo_v1.npz', 'control': OUT/'tactile_48362/00_push_control.episode.npz'}


def scene(*, moving=False):
    return scene_spec(moving=moving).compile()


def scene_spec(*, moving=False):
    spec = instrument(mj.MjSpec.from_file(str(SCENE)))
    if moving:
        spec.body('grinder').mocap = True
    # Scoring only. The sensor bus whitelists motor/IMU channels by name.
    for key, a, b in [('fork', 'basket_base', 'fork'), ('pad', 'finger_pad', 'cap')]:
        spec.add_sensor(name='judge_'+key, type=mj.mjtSensor.mjSENS_CONTACT,
                        objtype=mj.mjtObj.mjOBJ_GEOM, objname=a, reftype=mj.mjtObj.mjOBJ_GEOM,
                        refname=b, intprm=[2, 3, 1])
    return spec


def collect(path, output):
    with np.load(path, allow_pickle=False) as archive:
        qpos, ctrl = archive['qpos'], archive['ctrl']
        m = setup(archive, scene())
        start, fx, fy = archive['disturbance']
    d = mj.MjData(m)
    d.qpos[7:52] = qpos[0, 7:52]
    skin = Dex3Skin(m)
    bus, estimator = SensorBus(m), StandingH2()
    force = d.xfrc_applied[m.body('basket').id, :2]
    inputs, loads = [], []
    worst = 0.
    for i, command in enumerate(ctrl):
        if i == start:
            force[:] = fx, fy
        elif i == start+25:
            force[:] = 0.
        worst = max(worst, float(np.max(np.abs(d.qpos-qpos[i]))))
        mj.mj_step1(m, d)
        packet = bus.read(d.sensordata)
        estimator.update(packet)
        inputs.append(features(packet, estimator.wrench))
        d.ctrl[:] = command
        mj.mj_step2(m, d)
        bus.latch(d.sensordata, skin.sample(d))
        loads.append(d.sensor('judge_fork').data.copy())
    if worst > 1e-6 or d.warning.number.any():
        raise ValueError(f'Physical replay drift {worst}')
    with output.open('xb') as f:
        np.savez_compressed(f, features=inputs, fork_vector=loads, drift=worst, source=path.name)
    print(output, 'steps', len(inputs), 'drift', worst)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=FOLDER)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True, parents=True)
    for name, path in SOURCES.items():
        collect(path, args.folder/(name+'.npz'))
