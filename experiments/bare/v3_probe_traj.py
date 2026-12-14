"""Stage 1 probe frames along recorded trajectories (moving portafilter).

Renders rectified H2 stereo pairs at 1 s ticks of development episodes
(bare_01/turn0..3), with portafilter position in the rectified camera frame.
FoundationStereo supplies depth on Modal. Training episodes are separate
from the held-out episode. Simulator labels are supervision only.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.perception import stereo_rgbd as s
from experiments.common.bare import BareStation
from experiments.common.cell_teacher import save
from experiments.common.stable_review import load


def collect(root, dest):
    dest.mkdir(exist_ok=False, parents=True)
    g = s.Geometry()
    rows = dict(left=[], right=[], z=[], cls=[], tool=[], valid=[])
    meta = []
    for name in ('turn0', 'turn1', 'turn2', 'turn3','clear0','clear1','clear2','clear3'):
        folder = root/name
        info = load(folder/'initial.json')
        cfg = BareStation.draw(info['domain']['seed'])
        m, bed = cfg.build()
        eyes = s.Eyes(m, g)
        with np.load(folder/'world.npz') as w:
            qpos, dose = w['qpos'], w['dose']
        try:
            ticks = list(range(1000, min(len(qpos), 35000), 1000))
            for t in ticks:
                q = qpos[t]
                noise = cfg.noise
                rng = np.random.default_rng([cfg.seed, 5353, t])
                left, right = eyes.pair(q, bed.surface(), float(dose[t]), t, noise, rng)
                z, ids = eyes.truth(q, bed.surface(), float(dose[t]), t)
                from experiments.perception.stereo_bench import classes
                table = classes(m)
                c = np.where(ids >= 0, table[ids.clip(0)], 9).astype(np.int8)
                data = eyes.data
                cam = data.camera('head_left')
                rot = cam.xmat.reshape(3, 3)*[1, -1, -1]
                basket = data.body('basket').xpos.copy()
                v = (basket-cam.xpos) @ rot @ g.R.T
                rows['left'].append(left)
                rows['right'].append(right)
                rows['z'].append(z)
                rows['cls'].append(c)
                rows['tool'].append(v)
                rows['valid'].append(True)
                meta.append(dict(episode=name, seed=cfg.seed, tick=int(t)))
        finally:
            eyes.close()
        print(name, len(qpos), flush=True)
    with (dest/'frames.npz').open('xb') as f:
        np.savez_compressed(f, **{k: np.stack(v) for k, v in rows.items()})
    save(dest/'frames.json', dict(geometry=g.describe(), frames=meta,
                                  scope='stage 1 trajectory probe frames; simulator labels for probes only',
                                  data=digest(dest/'frames.npz')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('dest', type=Path)
    a = p.parse_args()
    collect(a.root, a.dest)
