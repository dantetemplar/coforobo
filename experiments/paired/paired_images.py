"""Balanced motor-choice supervision: offline counterfactual renders, not successful lifts."""
import argparse
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import crop
from coforobo.world.pickup_bc import place
from experiments.common.cell_data import pack, unpack
from experiments.common.cell_view import Eyes
from experiments.common.held_press import HeldCell
from experiments.paired.paired_scene import EXPOSURE, N, look, station


def readout(values):
    return np.concatenate([x.ravel() for x in values])


def sensor_noise(seed, state):
    # Same sensor perturbations for the alternatives within each matched set.
    rng = np.random.default_rng([seed, 800])
    sigmas = np.repeat([.0002, .005, .025, .001, .03, 0.], [45, 45, 45, 20, 66, 45])
    out = state+rng.normal(size=state.shape)*sigmas
    out[155:221] = np.maximum(0., out[155:221])
    return out.astype('f')


def state_from(cell, lag):
    packet = cell.controller.history[-lag][0]
    return readout([packet.q, packet.dq, packet.tau, packet.imu, packet.touch, cell.prev])


def camera(eyes, q, bed, cfg, seed):
    rgb = eyes.frame(q, bed.surface(), 0., EXPOSURE).rgb
    return crop(unpack(pack(rgb, cfg.noise, np.random.default_rng([seed, 811]))))


def generate(path, count):
    if path.exists():
        raise FileExistsError(path)
    cfg = station(33101, 0)
    m, bed = cfg.build()
    start = look(m)
    cell = HeldCell(cfg, m, bed, start[0])
    for q in start:
        problem = cell.step(q)
        if problem:
            raise ValueError(problem)
    if np.any(cell.trace['grip_n']):
        raise ValueError('Pre-contact prefix touched an object')
    ref = cell.trace['qpos'][EXPOSURE]
    light = m.light_diffuse.copy()/cfg.light
    colors = [m.mat('walnut').rgba, m.geom('handle').rgba, m.geom('counter').rgba]
    untinted = [v[:3].copy()/(cfg.tint[::-1] if i == 2 else cfg.tint) for i, v in enumerate(colors)]
    eyes = Eyes(m)
    images, states = [], []
    try:
        for k in range(count):
            seed = 34000+k
            env = station(seed, 0)
            rng = np.random.default_rng([seed, 717])
            shared = ref.copy()
            shared[60:62] = env.park
            shared[22:24] += rng.uniform(-.002, .002, 2)
            m.body('grinder').pos[:2] = [.416, .265]+np.asarray(env.pose[3:])
            m.light_diffuse[:] = light*env.light
            for i, v in enumerate(colors):
                v[:3] = untinted[i]*(env.tint[::-1] if i == 2 else env.tint)
            states.append(sensor_noise(seed, state_from(cell, env.lag_ms)))
            row = []
            for i in range(N):
                case = station(seed, i, jitter=1.6)
                place(m, case.pose[:3])
                shared[53:55] = m.qpos0[53:55]
                shared[56:60] = m.qpos0[56:60]
                row.append(camera(eyes, shared, bed, env, seed))
            images.append(row)
            if k % 5 == 0:
                print('sets', k+1, flush=True)
    finally:
        eyes.close()
    with path.open('xb') as f:
        np.savez_compressed(f, rgb=images, state=states, seeds=np.arange(34000, 34000+count))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    p.add_argument('--count', type=int, default=56)
    args = p.parse_args()
    generate(args.path, args.count)
