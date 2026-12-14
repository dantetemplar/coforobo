"""Reproject recorded stereo at the pre-action fill, and compare with an empty-basket control."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.appearance import before, check_exposures, stereo
from experiments.common.replay_sensors import scene


def verify(folder):
    with np.load(folder/'world.npz') as data:
        log = {k: data[k] for k in ('qpos', 'grinder_xy', 'dose', 'image_ms', 'image_fill', 'appearance', 'rgb', 'dt')}
        motion = data.get('station_xy')
    check_exposures(log)
    model = scene(moving=motion is not None)
    origin = model.body('grinder').pos[:2].copy()
    model.body('grinder').pos[:2] += log['grinder_xy']
    d = mj.MjData(model)
    worst = 0
    facts = {}
    with mj.Renderer(model, height=448, width=544) as renderer:
        for ms, measured in zip(log['image_ms'], log['rgb'], strict=True):
            d.qpos[:] = log['qpos'][ms]
            if motion is not None:
                d.mocap_pos[0, :2] = origin+motion[ms]
            mj.mj_forward(model, d)
            fill = before(log['dose'], ms)
            actual = stereo(renderer, model, d, fill)
            worst = max(worst, int(np.max(abs(actual.astype(int)-measured))))
            if ms in (1200, 16000, 27000):
                empty = stereo(renderer, model, d, 0.)
                diff = np.max(abs(measured.astype(int)-empty), axis=-1)
                facts[str(ms)] = dict(fill=fill, pixels_changed=(diff > 8).sum((1, 2)).tolist())
    if worst > 2 or any(facts['1200']['pixels_changed']) or min(facts['27000']['pixels_changed']) < 50:
        raise ValueError(f'Camera mismatch: {worst}, {facts}')
    return dict(pairs=len(log['image_ms']), max_rgb_error=worst, empty_control=facts)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    result = verify(args.folder)
    with (args.folder/'eyes.json').open('x') as out:
        json.dump(result, out, indent=2)
    print(result)
