"""Physical matched pre-contact branch test. Policy selects a joint block, never a tool pose."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.common.cell_view import Eyes
from experiments.common.held_press import HeldCell
from experiments.paired.paired_images import camera, sensor_noise, state_from
from experiments.paired.paired_policy import Policy
from experiments.paired.paired_scene import EXPOSURE, PREFIX, N, look, station


def issue(c, block):
    for u in block:
        q = np.zeros(c.model.nq)
        q[c.pos] = u
        problem = c.step(q)
        if problem:
            raise ValueError(problem)


def expose(cfg, m, bed, noise_seed):
    path = look(m)
    c = HeldCell(cfg, m, bed, path[0])
    issue(c, path[:, c.pos])
    if np.any(c.trace['grip_n']) or EXPOSURE+cfg.rgb_lag_ms > PREFIX:
        raise ValueError('Non-causal exposure or premature contact')
    eyes = Eyes(m)
    try:
        image = camera(eyes, c.trace['qpos'][EXPOSURE], bed, cfg, noise_seed)
    finally:
        eyes.close()
    return c, sensor_noise(noise_seed, state_from(c, cfg.lag_ms)), image


def score(w, failure=None):
    n = len(w['qpos'])
    z = (w['qpos'][:, 55]-w['qpos'][0, 55])*1000
    tilt = np.degrees(2*np.arcsin(np.linalg.norm(w['qpos'][:, 57:59], axis=1).clip(0, 1)))
    loaded = (w['grip_n'] > .5).all(1)
    supported = (w['mat_n'] >= .1) | (w['fork_n'] >= .25)
    held = (z > 110) & (tilt <= 3.) & loaded & ~supported
    if not failure and (n < 250 or not held[-250:].all()):
        failure = 'No stable level three-finger lift'
    if not failure and ((z > 5.) & (~loaded | supported | (tilt > 3.))).any():
        failure = 'Unstable airborne grasp'
    return dict(success=failure is None, failure=failure, samples=n, lift_mm=float(z[-1]),
                tilt_deg=float(tilt[-1]), peak_grip_N=float(w['grip_n'].sum(1).max()),
                final_min_finger_N=float(w['grip_n'][-250:].min()))


def trace(c):
    n = len(c.trace['ctrl'])
    return {k: np.asarray(c.trace[k][:n]) for k in ('qpos', 'qvel', 'ctrl', 'grip_n', 'mat_n', 'fork_n')}


def run_pair(root, dest, seed, pair, vision, blind, bank, *, jitter=1., live_only=False):
    if not 0 <= pair < N//2:
        raise ValueError('Unknown pair')
    directory = dest/f'{pair:02d}'
    directory.mkdir(exist_ok=False, parents=True)
    observed = []
    for i in [2*pair, 2*pair+1]:
        cfg = station(seed, i, jitter=jitter)
        m, bed = cfg.build()
        c, state, image = expose(cfg, m, bed, cfg.seed)
        observed.append((cfg, m, bed, state, image, np.asarray(c.trace['ctrl']), np.asarray(c.trace['qpos'])[:, :52]))
    a, b = observed
    report = dict(seed=seed, pair=pair, jitter=jitter, policy=digest(root/'actor.npz'),
                  rgb_changed=int(np.any(a[4] != b[4], axis=-1).sum()), cases=[])
    for key, index in [('sensor', 3), ('controls', 5), ('robot', 6)]:
        error = float(abs(a[index]-b[index]).max())
        report[key+'_max_delta'] = error
        if error > 1e-6:
            raise ValueError(f'Prefix mismatch: {key}: {error}')
    if not report['rgb_changed']:
        raise ValueError('Duplicate camera')
    with (directory/'observations.npz').open('xb') as f:
        np.savez_compressed(f, rgb=[a[4], b[4]], state=[a[3], b[3]], robot_prefix=[a[6], b[6]],
                            ctrl_prefix=[a[5], b[5]])
    for side, (cfg, m, bed, state, rgb, controls, _) in enumerate(observed):
        for variant in (('live',) if live_only else ('live', 'blind', 'swapped')):
            logits = blind.logits(state) if variant == 'blind' else vision.logits(
                state, rgb if variant == 'live' else observed[1-side][4])
            action = int(np.argmax(logits))
            intro = look(m)
            c = HeldCell(cfg, m, bed, intro[0])
            issue(c, intro[:, c.pos])
            np.testing.assert_array_equal(c.trace['ctrl'], controls)
            error = None
            try:
                issue(c, bank[action])
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                error = str(exc)
            log = trace(c)
            result = score(log, error)
            row = dict(side=side, variant=variant, action=action, teacher=pair*2+side, logits=logits.tolist(),
                       domain=asdict(cfg), **result)
            if variant == 'live' or pair == 0:
                with (directory/f'{side}_{variant}.npz').open('xb') as f:
                    np.savez_compressed(f, **log, end_qpos=c.data.qpos, end_qvel=c.data.qvel,
                                        schema=2, desired=np.asarray([h[6] for h in c.controller.history])[:len(log['ctrl'])])
            report['cases'].append(row)
            print(pair, side, variant, action, result, flush=True)
    save(directory/'results.json', report)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('pairs', type=int, nargs='+')
    p.add_argument('--jitter', type=float, default=1.)
    p.add_argument('--live-only', action='store_true')
    args = p.parse_args()
    vision, blind = [Policy(args.root/'actor.npz', vision=x) for x in (True, False)]
    bank = np.load(args.root/'bank.npz')['goals']
    for pair in args.pairs:
        run_pair(args.root, args.dest, args.seed, pair, vision, blind, bank, jitter=args.jitter, live_only=args.live_only)
