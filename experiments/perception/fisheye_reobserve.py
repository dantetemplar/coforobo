"""Re-observe a recorded heel-free episode with the H2 fisheye camera.

Exact physics replay of the issued commands (the same check as audit_bare
physics). At each recorded capture tick, render the fisheye sensor from the
replayed state, after verifying that state bit-for-bit against the record.
Proprioception, previous commands and ticks are copied unchanged. These are
DAgger training histories only (states visited by earlier pinhole policies);
never evaluation records.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from coforobo.world.pickup_bc import park
from experiments.perception import fisheye
from experiments.common.bare import BareCell, BareStation
from experiments.common.cell_teacher import save
from experiments.perception.fisheye_sight import VERSION
from experiments.common.stable_review import load


def reobserve(source, dest):
    info = load(source/'initial.json')
    cfg = BareStation.draw(info['domain']['seed'])
    if (cfg.seed >= 10**9 or info['domain'] != json.loads(json.dumps(__import__('dataclasses').asdict(cfg)))
            or info['domain']['pulse']):
        raise ValueError('Not an ordinary development history')
    with np.load(source/'world.npz') as data:
        w = dict(data)
    with np.load(source/'observations.npz') as data:
        obs = dict(data)
    captures = obs['ticks']-cfg.rgb_lag_ms
    if (captures % 100).any() or not np.all(np.diff(captures) == 100):
        raise ValueError('Unexpected capture schedule')
    dest.mkdir(exist_ok=False, parents=True)
    m, bed = cfg.build()
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = BareCell(cfg, m, bed, initial)
    eyes = fisheye.Eyes(m)
    frames = {}
    wanted = set(int(t) for t in captures)
    count = len(w['nominal'])
    cmd = initial.copy()
    try:
        def capture(t):
            if t in wanted:
                # Trace row k is the state after k steps.
                np.testing.assert_array_equal(c.data.qpos, w['qpos'][t] if t < count else w['end_qpos'])
                rng = np.random.default_rng([cfg.seed, 9313, t])
                frames[t] = eyes.frame(c.data.qpos, c.powder.surface(), c.dose, t, cfg.noise, rng)
        capture(0)
        for i, goal in enumerate(w['nominal']):
            cmd[c.pos] = goal
            error = c.step(cmd)
            if error and i+1 != count:
                raise ValueError((i, error))
            capture(i+1)
    finally:
        eyes.close()
    for key, v in c.trace.items():
        np.testing.assert_array_equal(v[:count], w[key])
    if set(frames) != wanted:
        raise ValueError('Missing capture')
    rgb = np.stack([frames[int(t)] for t in captures])
    with (dest/'observations.npz').open('xb') as f:
        np.savez_compressed(f, rgb=rgb, sensors=obs['sensors'], previous=obs['previous'], ticks=obs['ticks'])
    save(dest/'initial.json', dict(info, camera=VERSION, reobserved_from=str(source),
                                   source_world=digest(source/'world.npz'),
                                   source_observations=digest(source/'observations.npz'),
                                   exact_steps=count, captures=len(rgb)))
    print(source.name, count, len(rgb), flush=True)


def continuation(smooth, dest):
    """Camera frames along an offline teacher continuation (training only).

    The pinhole pipeline repeated the last pre-continuation frame here; with
    the fisheye windows the turning arm occludes the lamp window, so the
    actor must be trained on the real view. Capture at query-minus-latency
    ticks; settled bed from the end of the source episode.
    """
    source = Path(load(smooth/'source.json')['source'])
    if load(smooth/'source.json')['world'] != digest(source/'world.npz'):
        raise ValueError('Changed continuation source')
    info = load(source/'initial.json')
    cfg = BareStation.draw(info['domain']['seed'])
    with np.load(smooth/'world.npz') as data:
        q, dose = data['qpos'], data['dose']
    with np.load(source/'world.npz') as data:
        surface = data['final_surface']
    at = np.arange(100, len(q), 100)
    captures = np.maximum(0, at-cfg.rgb_lag_ms)
    dest.mkdir(exist_ok=False, parents=True)
    m, _ = cfg.build()
    eyes = fisheye.Eyes(m)
    try:
        rgb = np.stack([eyes.frame(q[t], surface, float(dose[t]), int(t), cfg.noise,
                                   np.random.default_rng([cfg.seed, 9314, int(t)])) for t in captures])
    finally:
        eyes.close()
    with (dest/'frames.npz').open('xb') as f:
        np.savez_compressed(f, rgb=rgb, at=at, captures=captures, camera=VERSION)
    save(dest/'source.json', dict(camera=VERSION, continuation=str(smooth), world=digest(smooth/'world.npz'),
                                  source=str(source), frames=digest(dest/'frames.npz')))
    print(smooth.name, len(rgb), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest', type=Path)
    p.add_argument('sources', nargs='+', type=Path)
    p.add_argument('--continuation', action='store_true')
    args = p.parse_args()
    for s in args.sources:
        (continuation if args.continuation else reobserve)(s, args.dest/s.name)
