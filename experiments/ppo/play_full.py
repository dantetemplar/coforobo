"""Deterministic physical validation of a native PPO checkpoint and independent replay."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.feedback.audit_feedback import replay
from experiments.common.estimator import StandingH2
from experiments.common.feedback_trial import trial
from experiments.ppo.ppo import Agent, Residual
from experiments.ppo.train_full import DEFAULT, VALIDATION, eval_cases, fingerprints, write_json


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=DEFAULT)
    p.add_argument('--step', type=int)
    p.add_argument('--case', type=int, choices=range(4), default=0)
    p.add_argument('--seed', type=int, default=VALIDATION)
    p.add_argument('--suite', choices=('push', 'stationary'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--video', action='store_true')
    args = p.parse_args()
    torch.set_num_threads(1)
    path = args.run / (f'policy_{args.step:04d}.pt' if args.step is not None else
                       json.loads((args.run/'latest.json').read_text())['checkpoint'])
    model = torch.load(path, weights_only=True, map_location='cpu')
    legacy = 'criterion' not in model['config']
    if model['config']['frozen'] != fingerprints(legacy=legacy) or 'backend' in model['config']:
        p.error('Expected native weights and the original frozen models')
    agent = Agent()
    agent.load_state_dict(model['model'])
    agent.eval()
    order = StandingH2().order
    policy = Residual(agent, order, deterministic=True)
    _, i, suite = list(eval_cases(VALIDATION))[args.case]
    seed, suite = args.seed, args.suite or suite
    folder = args.output.resolve()
    folder.parent.mkdir(parents=True, exist_ok=True)
    row, _, _ = trial((folder.parent, i, suite, True, folder.name), learner=policy, seed=seed)
    print('Checkpoint', path, 'physical task:', row['task_success'], row.get('failure', ''), flush=True)
    info = dict(checkpoint=str(path.resolve()), step=model['iteration'], seed=seed, index=i, suite=suite)
    write_json(folder/'ppo.json', info)
    if 'failure' in row:
        raise SystemExit(1)
    verified = Residual(agent, order, deterministic=True)
    result = replay(folder, residual=verified)
    commands = np.stack([r[1] for r in policy.records])
    np.testing.assert_array_equal(commands, [r[1] for r in verified.records])
    result.update(**info, decisions=len(commands), max_latent=float(abs(commands).max()), task_success=row['task_success'])
    write_json(folder/'replay.json', result)
    print(json.dumps(result, indent=2), flush=True)
    if args.video:
        from experiments.common.feedback_video import render
        render(folder)
    if row['contact']['review']:
        print('Contact outlier: review trace separately')


if __name__ == '__main__':
    main()
