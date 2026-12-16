"""Causal recovery probe: live residual versus frozen quiet actions under one impulse."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coforobo.expert.env import EnvConfig, ExpertEnv
from coforobo.expert.policy import ExpertPolicy


def probe(ref: Path, checkpoint: Path, start: int, steps: int, force: float) -> dict:
    torch.set_num_threads(1)
    policy = ExpertPolicy(checkpoint)
    env = ExpertEnv(ref, EnvConfig(**policy.meta['env']))
    onset = 100
    pulse = dict(at=onset, duration=40, body='right_hand_mount', force=[0., force, 0.])
    if start+steps*env.cfg.control_steps > env.reference.length or steps*env.cfg.control_steps < 300:
        raise ValueError('Need a complete window with time for recovery')
    quiet = []
    stats = {}
    for mode in ('quiet', 'live', 'replay', 'base'):
        env.reset(start, steps, pushes=[] if mode == 'quiet' else [pulse])
        deviation, changes = [], []
        while not env.done:
            index = len(deviation)
            if index >= len(quiet) and mode != 'quiet':
                raise RuntimeError('Quiet trajectory too short for paired measurement')
            action, label = policy.label(env)
            if mode == 'quiet':
                quiet.append(action)
            elif mode == 'replay':
                action = quiet[index]
            elif mode == 'base':
                action = np.zeros_like(action)
            else:
                changes.append(float(np.max(abs(action-quiet[index]))))
            before = len(env.cell.trace['ctrl'])
            env.step(action)
            if mode == 'live' and not env.failure:
                np.testing.assert_allclose(label, env.cell.trace['ctrl'][before], rtol=0., atol=1e-10)
            k = min(env.tick, env.reference.length-1)
            delta = env.data.qpos[-7:-4]-env.reference.qpos[k, -7:-4]
            deviation.append(float(1000*np.linalg.norm(delta)))
        row = dict(tick=env.tick, failure=env.failure, peak_mm=max(deviation),
                   mean_mm=float(np.mean(deviation)), final_mm=deviation[-1])
        if changes:
            pre = onset//env.cfg.control_steps
            row.update(before_max=max(changes[:pre], default=0.), response_max=max(changes[pre:], default=0.))
        stats[mode] = row
    return dict(reference=str(ref), checkpoint=str(checkpoint), start=start, pulse=pulse, windows=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--start', type=int, default=45000)
    parser.add_argument('--steps', type=int, default=45)
    parser.add_argument('--force', type=float, default=1.)
    parser.add_argument('--out', type=Path, required=True)
    args = vars(parser.parse_args())
    out = args.pop('out')
    result = json.dumps(probe(**args), indent=2, allow_nan=False)
    with out.open('x') as f:
        f.write(result + '\n')
    print(result)


if __name__ == '__main__':
    main()
