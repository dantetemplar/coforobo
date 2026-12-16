"""Compare the hybrid controller and its PPO residual under identical impulses."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coforobo.expert.env import EnvConfig, ExpertEnv
from coforobo.expert.policy import ExpertPolicy
from coforobo.expert.reference import CTRL


def evaluate(ref: Path, checkpoint: Path | None, *, start: int = 0, horizon: int | None = None,
             push_at: int | None = None, force: float = 1., baseline: bool = False,
             replay: np.ndarray | None = None, record: Path | None = None) -> dict:
    torch.set_num_threads(1)
    policy = ExpertPolicy(checkpoint) if checkpoint else None
    if policy and policy.meta.get('controller') != 'hybrid-v1':
        raise ValueError('Not a hybrid residual checkpoint')
    cfg = EnvConfig(**policy.meta['env']) if policy else EnvConfig()
    env = ExpertEnv(ref, cfg)
    pushes = []
    if push_at is not None:
        pushes.append(dict(body='right_hand_mount', at=push_at, duration=40, force=[0., force, 0.]))
    env.reset(tick=start, horizon_steps=horizon, pushes=pushes)
    actions, errors = [], []
    while not env.done:
        if replay is not None:
            if len(actions) == len(replay):
                break
            action = replay[len(actions)]
        elif baseline or policy is None:
            action = np.zeros(len(CTRL))
        else:
            action = policy.act(*env.observe())
        actions.append(action)
        env.step(action)
        k = min(env.tick, env.reference.length-1)
        errors.append(float(np.linalg.norm(env.data.qpos[-7:-4]-env.reference.qpos[k,-7:-4])*1000))
    cell = env.cell
    report = env.report or {}
    if record:
        with record.open('xb') as f:
            trace: dict = {k: np.asarray(v) for k, v in cell.trace.items()}
            np.savez_compressed(f, actions=actions, error_mm=errors, **trace)
    reached = env.tick == env.reference.length and not env.failure
    completed = bool(start == 0 and reached and report.get('physical'))
    support = np.asarray(cell.trace['base_n'])
    support_min = {}
    if report and not env.failure:
        q = np.asarray(cell.trace['qpos'])
        carry = np.flatnonzero(q[:, -5]-q[0, -5] > .090)
        if len(carry) and carry[0] >= 399:
            turn = carry[0]+100
            support_min['carry_N'] = float(support[turn-499:turn+1].min())
        support_min['final_N'] = float(support[-500:].min())
    landing = env.reference.stages.get('land', env.reference.source_len)
    unloaded = int((support[max(0, landing-start):] <= .5).sum()) if env.tick > landing else None
    return dict(start=start, tick=env.tick, steps=len(actions), reference=str(ref), support_min=support_min,
                unsupported_after_landing_ms=unloaded,
                mode='replay' if replay is not None else 'ppo' if policy and not baseline else 'base',
                checkpoint=str(checkpoint) if checkpoint else None, pushes=pushes,
                failure=env.failure or report.get('failure'), reached_end=reached, completed=completed,
                window_passed=bool(env.done and not env.failure and not report.get('failure')),
                events=sorted(env.events), picked=bool(cell.picked), dose=cell.dose, returned=bool(cell.returned),
                peak_N=env.peak, max_offset_mm=env.max_offset*1000, residual_rms=float(np.mean(np.square(actions))**.5),
                tamper_error_mm=float(np.mean(errors)), final_error_mm=errors[-1], audit=report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ref', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--horizon', type=int)
    parser.add_argument('--push-at', type=int, help='milliseconds after reset')
    parser.add_argument('--force', type=float, default=1.)
    parser.add_argument('--baseline', action='store_true')
    parser.add_argument('--record', type=Path)
    parser.add_argument('--out', type=Path)
    args = vars(parser.parse_args())
    out = args.pop('out')
    result = json.dumps(evaluate(**args), indent=2, allow_nan=False)
    print(result)
    if out:
        with out.open('x') as f:
            f.write(result + '\n')


if __name__ == '__main__':
    main()
