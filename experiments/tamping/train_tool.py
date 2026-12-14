"""Episodic policy search on free tools. No target finger angles, palm or digit reward."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.common.tool_geometry import VERSION
from experiments.common.tool_rig import Trials


def box(side):
    # Reachable motor exploration bounds, never a set of expert actions.
    if side == 'right':
        low = [90., 61., -3., -.12, -.18, -.4, 1.41, 0., 1.41, 0.]
        high = [102., 83., 3., .12, .14, 0., 1.5707, .31, 1.5707, .31]
    else:
        # Preserve the left arm's DK1 path and change only finger motor outputs.
        low = [94., -74., 0., -.08, .04, 0., -1.5707, -.44, -1.5707, -.25]
        high = [94., -74., 0., .08, .22, .18, -1.47, -.11, -1.47, 0.]
    return np.array(low), np.array(high)


def evaluate(env, actions, shift=None, force=None):
    xyz, tilt, loads = env.runs(actions, shift=shift, force=force)
    pressure = loads.sum(2)
    air = xyz[:, 935:, 2].min(1)
    height = xyz[:, -1, 2]
    gap = (pressure[:, 650:] < .3).sum(1)
    lean = tilt[:, 510:].max(1)
    offset = xyz[:, :, :2].copy()
    offset[:, :, 0] -= 1000*env.dx
    error = np.linalg.norm(offset[:, 500:], axis=2).max(1)
    squeeze = pressure[:, 475:].mean(1)
    peak = pressure.max(1)
    approach = pressure[:, :210].max(1)
    # Never allow a falling tool or a contact spike to score well.
    retained = (air > 90) & (gap == 0) & (height > 90)
    score = (4*retained+np.clip(height/50., -1., 2.) + 2*np.exp(-lean/2.)+1.5*np.exp(-error/2.)
             - .09*np.minimum(lean, 30) - .08*np.minimum(error, 30) - .004*squeeze
             - .01*np.maximum(0., peak-75) - .1*np.minimum(approach, 20.))
    good = retained & (lean < 3.) & (error < 4.) & (peak < 130) & (approach < .5)
    return np.column_stack((score, good, height, lean, error, squeeze, peak, approach, gap))


def conditions(seed, n, scale, stress=False):
    rng = np.random.default_rng(seed)
    for i in range(n):
        shift = rng.uniform(-.45, .45, 2)*scale
        az = rng.uniform(-np.pi, np.pi)
        size = rng.uniform(1., 3.)*scale
        fx, fy = size*np.cos(az), size*np.sin(az)
        if stress:
            # Lateral pushes at the foot and upward contact resistance, with
            # a deliberately conservative torsional friction model in training.
            yield shift, [fx, fy, (12. if i % 2 else 0.)*scale, .04*fy, -.04*fx, .008*fx]
        else:
            yield shift, [fx, fy, 0.]


def train(folder, side, seed, generations, size, workers, stress=False):
    folder.mkdir(parents=True, exist_ok=False)
    env = Trials(side, workers)
    if stress:
        if side != 'right':
            raise ValueError('Stress torque is for the tamper only')
        for i in range(env.model.ngeom):
            geom = env.model.geom(i)
            if geom.name.startswith('wood_'):
                geom.friction[:] = [.92, .0005, .0001]
    rng = np.random.default_rng(seed)
    low, high = box(side)
    if stress:
        low[:3], high[:3] = [94, 70, -1.], [101, 80, 1.]
        low[3], high[3] = -.035, .035
        low[[6, 8]] = 1.48
    spread = .30*(high-low)
    center = (high+low)*.5
    top = []
    for k in range(generations):
        # Antithetic population; robust return over matched plant perturbations.
        z = rng.normal(size=(size//2, len(low)))
        actions = np.clip(center+spread*np.concatenate([z, -z]), low, high)
        actions[0] = center
        results = [evaluate(env, actions)]
        for shift, force in conditions(seed+100+k, 1 if k < 5 else 2, min(1., (k+1)/10), stress):
            results.append(evaluate(env, actions, shift, force))
        metrics = np.array(results)
        rewards = metrics[:, :, 0]
        robust = .5*(rewards.min(0)+rewards.mean(0))
        order = np.argsort(robust)[::-1]
        best = order[0]
        top.extend(actions[order[:2]])
        elite = actions[order[:max(5, size//6)]]
        center = .25*center+.75*elite.mean(0)
        spread = np.maximum(.016*(high-low), .25*spread+.75*elite.std(0))
        print(k, round(float(robust[best]), 3), metrics[0, best, 2:8].round(2), int(metrics[:, :, 1].min(0).sum()), flush=True)
        with (folder/f'gen_{k:02d}.npz').open('xb') as f:
            np.savez_compressed(f, actions=actions, metrics=metrics, center=center, spread=spread)
    finalists = np.vstack([center, top[-20:]])
    dev = np.array([evaluate(env, finalists)] + [evaluate(env, finalists, *c) for c in conditions(seed+2000, 8, 1., stress)])
    merit = dev[:, :, 1].sum(0)+.3*dev[:, :, 0].mean(0)+.3*dev[:, :, 0].min(0)
    best = merit.argmax()
    action = finalists[best]
    with (folder/'policy.npz').open('xb') as f:
        np.savez(f, version=VERSION, side=side, action=action, candidates=finalists, validation=dev)
    tests = np.array([evaluate(env, action, *c)[0] for c in conditions(seed+4000, 20, 1., stress)])
    control = evaluate(env, np.r_[action[:3], env.open])[0]
    with (folder/'test.json').open('x') as out:
        json.dump(dict(seed=seed, stress=stress, side=side, generations=generations, size=size, action=action.tolist(),
                       passed=int(tests[:, 1].sum()), rows=tests.tolist(), open_control=control.tolist()), out, indent=2)
    print(action, 'test', tests[:, 1].sum(), 'open', control, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('side', choices=('left', 'right'))
    p.add_argument('folder', type=Path)
    p.add_argument('--seed', type=int, default=23567)
    p.add_argument('--generations', type=int, default=20)
    p.add_argument('--size', type=int, default=36)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--stress', action='store_true')
    args = p.parse_args()
    train(args.folder, args.side, args.seed, args.generations, args.size, args.workers, args.stress)
