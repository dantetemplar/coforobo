"""Stage 1 data: synthetic RGB-D probe frames with tool pose and classes.

Renders only the H2 fisheye stereo (h2-rgbd-1) at the reset poses of 24
development scenes; FoundationStereo then computes depth on Modal. Labels
(portafilter position in the rectified left-camera frame, depth and class
truth) come from the simulator and are used only for supervised probes.
"""
import argparse
from pathlib import Path

import numpy as np

from coforobo.env.bare import BareStation, rest_pose
from coforobo.perception import stereo_rgbd as s
from coforobo.util import save
from experiments.probes.stereo_bench import classes


def references(root):
    """Robot reference poses for synthetic reset frames (development episodes)."""
    rows = []
    for seed in (831091, 821041, 821042):
        with np.load(root.parent/'hold_01'/f's{seed}'/'world.npz') as data:
            rows.append(data['qpos'][:500:100, :52])
    return np.stack(rows)


def collect(root, dest, scenes=24, start=18120000):
    dest.mkdir(exist_ok=False, parents=True)
    g = s.Geometry()
    refs = references(root)
    rows = dict(left=[], right=[], z=[], cls=[], tool=[], valid=[])
    meta = []
    for k in range(scenes):
        seed = start+k
        cfg = BareStation.draw(seed)
        m, bed = cfg.build()
        table = classes(m)
        eyes = s.Eyes(m, g)
        try:
            q0 = m.qpos0.copy()
            q0[53:60] = rest_pose(m)
            ref = refs[k % len(refs)]
            for j, robot in enumerate(ref):
                q = q0.copy()
                q[:52] = robot
                noise = cfg.noise
                rng = np.random.default_rng([seed, 4242, j])
                left, right = eyes.pair(q, bed.surface(), 0., 100*j, noise, rng)
                z, ids = eyes.truth(q, bed.surface(), 0., 100*j)
                c = np.where(ids >= 0, table[ids.clip(0)], 9).astype(np.int8)
                # Rectified left-camera frame: optical axes of the head camera rotated by g.R.
                data = eyes.data
                cam = data.camera('head_left')
                rot = cam.xmat.reshape(3, 3)*[1, -1, -1]
                basket = data.body('basket').xpos.copy()
                v = (basket-cam.xpos) @ rot @ g.R.T
                uv = s.FOCAL*v[:2]/v[2]+[g.cx, g.cy]
                inside = 0 <= uv[0] < g.width and 0 <= uv[1] < g.height
                if inside:
                    zz = z[int(round(uv[1])), int(round(uv[0]))]
                    if np.isfinite(zz):
                        if abs(zz-v[2]) > .02:
                            raise ValueError(f'Label projection mismatch {zz} {v[2]}')
                rows['left'].append(left)
                rows['right'].append(right)
                rows['z'].append(z)
                rows['cls'].append(c)
                rows['tool'].append(v)
                rows['valid'].append(inside)
                meta.append(dict(seed=seed, pose=j, tick=100*j, scene=k, labels=str(seed)))
        finally:
            eyes.close()
        print('scene', k, seed, flush=True)
    with (dest/'frames.npz').open('xb') as f:
        np.savez_compressed(f, **{key: np.stack(v) for key, v in rows.items()})
    save(dest/'frames.json', dict(geometry=g.describe(), frames=meta, classes=[int(v) for v in classes(m)],
                                  scope='stage 1 synthetic probe frames; simulator labels for probes only',
                                  data=__import__('dino_encoder').digest(dest/'frames.npz')))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--scenes', type=int, default=24)
    p.add_argument('--start', type=int, default=18120000)
    a = p.parse_args()
    collect(a.root, a.dest, a.scenes, a.start)
