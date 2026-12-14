"""Calibrate the learned fast loop on complete live cycles, before paired evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from experiments.common.disturb import TorsoPush, balance
from experiments.common.feedback_trial import trial
from experiments.ppo.joint_policy import load_actor
from experiments.feedback.reflex import Reflex
from experiments.common.replay_sensors import scene
from experiments.ppo.train_joint import BASE, DEFAULT, joint_rewards
from experiments.feedback.train_reflex import ROOT, save

# Predeclared body and finger gain candidates; the zero control is reported separately.
GAINS = [(1., 1.), (.5, .25), (.25, .10), (.10, .03), (0., 0.)]


def run(job):
    weights, index = job
    torch.set_num_threads(1)
    policy = load_actor(BASE, DEFAULT/'policy_0006.pt')
    reflex = Reflex(weights)
    body, tool = [(TorsoPush(6557, 85, 0., -38.), None),
                  (TorsoPush(6631, 115, 32., 0.), (6631, 50, 5., -4.))][index]
    row, log, vectors = trial((None, 0, 'reset', True, 'search'), seed=731441+index, student=policy,
                              air_impulse=tool, torso_push=body, collect=True, capture=False, reflex=reflex)
    task = joint_rewards(log, vectors, len(policy.records), row['task_success'])
    info = balance(scene(), log['qpos'], body.start, body.duration)
    row['balance'] = info
    row['air_impulse'] = tool
    row['score'] = float(task.sum()-.2*info.get('torso_deviation_deg', 0.)-.02*sum(info.get('foot_xy_max_mm', [])))
    return row


def train(root, workers):
    folder = root/'fit'
    folder.mkdir(exist_ok=False)
    initial = Reflex.load(root/'init/body.npz').weights
    candidates = [initial*np.repeat([body, hand], [6, 16]) for body, hand in GAINS]
    for i, weights in enumerate(candidates):
        save(folder/f'candidate_{i}.npz', weights)
    with ProcessPoolExecutor(workers, mp_context=get_context('spawn')) as pool:
        jobs = [(p, i) for p in candidates for i in range(2)]
        results = []
        for j, row in enumerate(pool.map(run, jobs)):
            with (folder/f'rollout_{j:02d}.json').open('x') as out:
                json.dump(row, out, indent=2, allow_nan=False)
            results.append(row)
            print(j, row['samples'], row['task_success'], row['failure'] if 'failure' in row else '', row['score'], flush=True)
    scores = np.array([r['score'] for r in results]).reshape(-1, 2).mean(1)
    best = int(scores[:-1].argmax())
    save(root/'fast.npz', candidates[best])
    with (folder/'summary.json').open('x') as out:
        json.dump(dict(gains=GAINS, scores=scores.tolist(), candidate=best, control=len(scores)-1,
                       better_than_control=bool(scores[best] > scores[-1])), out, indent=2)
    print('best nonzero candidate', best, 'scores', scores, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--workers', type=int, default=5, choices=range(1, 6))
    args = p.parse_args()
    train(args.root, args.workers)
