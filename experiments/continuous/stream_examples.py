"""Continuous pickup supervision. Offline IK and scene rendering, never deployed."""
import argparse
from pathlib import Path

import numpy as np

from coforobo.world.pickup_bc import approach_from_park, place
from coforobo.world.pickup_motion import expert_approach, pickup_plan
from experiments.common.cell_teacher import PROFILES
from experiments.common.tool_geometry import load
from experiments.common.press_cell import Station
from experiments.common.tamp_teacher import grind_paths

ROOT = Path('out/contact_rl/stream_bc_01')
TIMES = [500, 900, 1300, 1700, 2100]


def poses(seed):
    rng = np.random.default_rng(seed)
    while True:
        x, y, angle = rng.uniform([.359, .023, 32.], [.418, .071, 56.])
        a = np.radians(angle)
        heel = [x, y]-.175*np.array([np.cos(a), np.sin(a)])
        if (abs(heel-[.39, 0.])+.015 <= [.17, .127]).all():
            yield np.array([x, y, angle])


def targets(m, pose, grip):
    place(m, pose)
    plan = approach_from_park(m, pickup_plan(m, expert_approach(m), lift_only=True))
    blocks = []
    for key, block in grind_paths(m, grip, paths=plan):
        blocks.append(block[:, 7:52])
        if key == 'pickup':
            break
    return np.vstack(blocks)


def shard(dest, seed, n):
    from experiments.common.cell_view import Eyes
    from experiments.common.cell_data import pack, unpack
    from coforobo.perception.dino_encoder import crop
    if dest.exists():
        raise FileExistsError(dest)
    cfg = Station.draw(seed)
    m, bed = cfg.build()
    grip = load(PROFILES)['left']
    eye = Eyes(m)
    # Robot-only movement from the development prefix for base sway and encoder lag.
    src = Path('out/contact_rl/paired_01/test/00/0_live.npz')
    with np.load(src) as w:
        ref = w['qpos'][TIMES, :52]
    with np.load(src.parents[2]/'bank.npz') as w:
        baseline = w['goals'][0]
    light = m.light_diffuse.copy()/cfg.light
    colors = [m.mat('walnut').rgba, m.geom('handle').rgba, m.geom('counter').rgba]
    neutral = [v[:3].copy()/(cfg.tint[::-1] if i == 2 else cfg.tint) for i, v in enumerate(colors)]
    rng = np.random.default_rng([seed, 715])
    proposed = poses(seed)
    rows, rejected = [], []
    try:
        for i in range(n):
            for _ in range(32):
                pose = next(proposed)
                try:
                    goal = targets(m, pose, grip)
                except ValueError as exc:
                    if not str(exc).startswith('Unreachable left target'):
                        raise
                    rejected.append(pose)
                    continue
                break
            else:
                raise ValueError('No feasible training target')
            env = Station.draw(seed*1000+i)
            m.body('grinder').pos[:2] = [.416, .265]+np.asarray(env.pose[3:])
            m.light_diffuse[:] = light*env.light
            for j, v in enumerate(colors):
                v[:3] = neutral[j]*(env.tint[::-1] if j == 2 else env.tint)
            q = m.qpos0.copy()
            q[60:62] = env.park
            q[55] -= .00002
            rgb = []
            for k, t in enumerate(TIMES):
                q[:52] = ref[k]
                if k:
                    # Do not let the apparent arm position alone label the required movement.
                    alpha = rng.uniform(0., 1.)
                    q[24:31] += alpha*(goal[t-600, 17:24]-baseline[t-600, 17:24])
                q[22:24] += rng.normal(0., .001, 2)
                q[:2] += rng.normal(0., .0002, 2)
                frame = eye.frame(q, bed.surface(), 0., t).rgb
                rgb.append(crop(unpack(pack(frame, env.noise, rng))).copy())
            rows.append((pose, goal[::10].astype('f'), rgb))
            if i % 16 == 0:
                print(i, flush=True)
    finally:
        eye.close()
    pose, goal, images = zip(*rows)
    with dest.open('xb') as f:
        np.savez_compressed(f, reset=pose, goals=goal, rgb=images, seed=seed, rejected=rejected)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--count', type=int, default=128)
    args = p.parse_args()
    shard(args.dest, args.seed, args.count)
