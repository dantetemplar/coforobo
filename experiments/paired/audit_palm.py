"""Reintegrate a one-arm palm test from recorded motor controls, without the planner."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.world.pickup import SCENE
from coforobo.world.pickup_bc import place
from experiments.common.demo import reset_scene
from experiments.paired.palm import Judge, score


def audit(folder):
    report = json.loads((folder/'result.json').read_text())
    with np.load(folder/'world.npz', allow_pickle=False) as archive:
        w = dict(archive)
    pose = reset_scene(report['seed'])
    np.testing.assert_array_equal(pose, w['truth'])
    m = mj.MjModel.from_xml_path(str(SCENE))
    place(m, pose[:3])
    d = mj.MjData(m)
    if m.neq or m.nmocap or m.opt.timestep != .001 or not np.isclose(m.body('basket').mass[0], .38):
        raise ValueError('Unexpected physical setup')
    # Reset robot motor positions only. The tool, switch, floating base and all
    # velocities come from the model reset, never from intermediate snapshots.
    motor = m.jnt_qposadr[m.actuator_trnid[:, 0]]
    d.qpos[motor] = w['qpos'][0, motor]
    np.testing.assert_array_equal(d.qpos, w['qpos'][0])
    judge = Judge(m)
    errors = dict(qpos=0., contacts=0.)
    if len(w['ctrl']) != len(w['qpos']) or len(w['ctrl']) < report['curl_start_ms']+1000:
        raise ValueError('Incomplete controls')
    for i, controls in enumerate(w['ctrl']):
        errors['qpos'] = max(errors['qpos'], float(abs(w['qpos'][i]-d.qpos).max()))
        mj.mj_step1(m, d)
        d.ctrl[:] = controls
        mj.mj_step2(m, d)
        for k, v in judge.sample(m, d).items():
            errors['contacts'] = max(errors['contacts'], float(np.max(np.abs(w[k][i]-v))))
    if d.warning.number.any() or not np.isfinite(d.qpos).all() or max(errors.values()) > 1e-7:
        raise ValueError(f'Physics replay mismatch: {errors}')
    result = score(w, report['curl_start_ms'], judge.other)
    for k, value in result.items():
        if report[k] != value:
            raise ValueError('Different score: '+k)
    return dict(seed=report['seed'], steps=len(w['ctrl']), errors=errors, **result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders', type=Path, nargs='+')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    results = [audit(folder) for folder in args.folders]
    if args.output:
        with args.output.open('x') as out:
            json.dump(results, out, indent=2, allow_nan=False)
    for result in results:
        print(result['seed'], result['steps'], result['errors'], 'supported:', result['palm_supported'],
              'continuous:', result['continuous_transfer'])
