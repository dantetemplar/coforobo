"""Offline-only motor supervision for randomly placed tools and station.

These are kinematic targets and synthetic eye observations, NOT successes.
No world pose is included among the features or supervised targets.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from coforobo.world.pickup_bc import place
from experiments.common.cell_data import pack, unpack
from experiments.common.cell_teacher import PROFILES, save
from experiments.common.cell_view import Eyes
from experiments.common.palm_press import Tamp
from experiments.common.press_cell import Station
from experiments.common.tamp_teacher import grind_paths
from experiments.common.tool_geometry import load


def labels(m, cfg, grip):
    chunks = []
    for key, block in grind_paths(m, grip):
        chunks.append(block[:, 7:52])
        if key == 'withdraw':
            break
    # Independent motor target for the parked tamper. Same robot IK and
    # TCP as the teacher; neither actual coffee nor any interaction implied.
    teacher = SimpleNamespace(model=m, cell=SimpleNamespace(domain=cfg), last=block[-1])
    Tamp.plan_reach(teacher, 36.5, .012, 1.465, 1.432, 16.)
    return np.vstack(chunks)[::10].astype('f'), teacher.lift[0, 38:45].copy()


def collect(folder, start, count):
    folder.mkdir(exist_ok=False, parents=True)
    cfg = Station.draw(start)
    m, bed = cfg.build()
    grip = load(PROFILES)['left']
    with np.load('out/contact_rl/hold_01/s831091/world.npz') as data:
        reference = data['qpos'][[0,100,200,300,400], :52]
    light = m.light_diffuse.copy()/cfg.light
    colors = [m.mat('walnut').rgba, m.geom('handle').rgba, m.geom('counter').rgba]
    neutral = [v[:3].copy()/(cfg.tint[::-1] if i == 2 else cfg.tint) for i, v in enumerate(colors)]
    eyes = Eyes(m)
    rows, rejected = [], []
    try:
        for seed in range(start, start+count):
            if not 0 <= seed < 1000000000:
                raise ValueError('Reserved evaluation region')
            env = Station.draw(seed)
            # Synthetic resets only. This model never executes student actions.
            place(m, env.pose[:3])
            m.qpos0[60:62] = env.park
            m.body('grinder').pos[:2] = [.416, .265]+np.asarray(env.pose[3:])
            m.light_diffuse[:] = light*env.light
            for i, v in enumerate(colors):
                v[:3] = neutral[i]*(env.tint[::-1] if i == 2 else env.tint)
            try:
                motor, right = labels(m, env, grip)
            except ValueError as exc:
                if 'Unreachable' not in str(exc):
                    raise
                rejected.append(dict(seed=seed, failure=str(exc)))
                continue
            q = m.qpos0.copy()
            rng = np.random.default_rng([seed, 264])
            frames = []
            for k, body in enumerate(reference):
                q[:52] = body
                if k:
                    q[55] = m.qpos0[55]-.000019
                    q[:2] += rng.normal(0., .00016, 2)
                    q[22:24] += rng.normal(0., .00045, 2)
                    q[24:31] = motor[k*10, 17:24]
                raw = eyes.frame(q, bed.surface(), 0., 100*k).rgb
                rgb = unpack(pack(raw, env.noise, rng))
                frames.append(rgb[:, 192:336, 160:336].copy())
            rows.append((seed, motor, right, frames))
            if len(rows)%16 == 0:
                print(seed, len(rows), len(rejected), flush=True)
    finally:
        eyes.close()
    seeds, motor, hand, frames = zip(*rows)
    with (folder/'examples.npz').open('xb') as f:
        np.savez_compressed(f, seeds=seeds, goals=motor, right=hand, rgb=frames)
    save(folder/'manifest.json', dict(start=start, count=count, accepted=len(rows), rejected=rejected))
    print(len(rows), len(rejected), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('start', type=int)
    p.add_argument('count', type=int)
    collect(**vars(p.parse_args()))
