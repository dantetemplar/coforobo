"""Additional paired transfer probe: untrained horizontal impulse on the lifted basket."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from experiments.common.feedback_trial import trial
from experiments.ppo.joint_policy import load_actor
from experiments.ppo.train_joint import BASE, DEFAULT

# Unlike the pre-grasp slide in training, the force acts during free carry.
PROBES = ((6520, 50, 3.8, -5.3), (6520, 60, 8.9, -5.8), (6590, 74, 12.3, -2.5))


def run(case):
    folder, root, index, step = case
    torch.set_num_threads(1)
    model = load_actor(BASE, root/f'policy_{step:04d}.pt')
    seed = 957320+index
    name = f'{index:02d}_{step:04d}'
    trial((folder, 0, 'reset', True, name), seed=seed, student=model, air_impulse=PROBES[index])
    record = folder/name
    row = json.loads((record/'result.json').read_text())
    with np.load(record/'world.npz') as w:
        np.testing.assert_array_equal(w['air_impulse'], PROBES[index])
        i = PROBES[index][0]-1
        free = bool(len(w['dose']) > i and w['grip_n'][i].min() > .5 and w['mat_n'][i] < .1
                    and w['fork_n'][i] < .25 and w['basket_xyz'][i, 2]-w['basket_xyz'][0, 2] > .110)
    print(name, free, row['task_success'], row.get('failure'), flush=True)
    return dict(seed=seed, scene=row['scene'], impulse=row['air_impulse'], free_before=free,
                success=row['task_success'], failure=row.get('failure'), step=step, samples=row['samples'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--workers', type=int, default=3, choices=range(1, 5))
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    last = json.loads((args.root/'config.json').read_text())['updates']
    jobs = [(args.output, args.root, i, step) for i in range(len(PROBES)) for step in (0, last)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        rows = list(pool.map(run, jobs))
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if a['scene'] != b['scene'] or a['impulse'] != b['impulse']:
            raise ValueError('Different conditions')
    with (args.output/'comparison.json').open('x') as out:
        json.dump(rows, out, indent=2)
