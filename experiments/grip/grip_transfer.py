"""Post-training study on a fresh disturbance seed. No gradient updates or checkpoint selection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from experiments.grip.check_grip import compare
from experiments.grip.grip_env import GripEnv, TEST, sample
from experiments.grip.grip_ppo import FOLDER, GripNet, digest, episode, write

ENV = MODELS = None


def run(job):
    global ENV, MODELS
    root, seed, i = job
    if MODELS is None:
        torch.set_num_threads(1)
        ENV = GripEnv()
        MODELS = []
        for step in (0, 80):
            model = GripNet().eval()
            model.load_state_dict(torch.load(root/f'policy_{step:04d}.pt', weights_only=True,
                                             map_location='cpu')['model'])
            MODELS.append(model)
    case = sample(seed, i, TEST, push=i < 32)
    rows = []
    for controller, gain in [(MODELS[0], 1.), (MODELS[1], 1.), (MODELS[1], .25)]:
        ENV.gain = gain
        metrics, batch = episode(ENV, controller, case)
        metrics['mean_action'] = batch['actions'].mean(0).tolist()
        rows.append(metrics)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=FOLDER)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=644109)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with ProcessPoolExecutor(5, mp_context=get_context('spawn')) as pool:
        sets = list(pool.map(run, [(args.root, args.seed, i) for i in range(48)]))
    assert all(group[0]['case'] == group[1]['case'] == group[2]['case'] for group in sets)
    summary = dict(seed=args.seed, sha256=digest(args.root/'policy_0080.pt'), modes=['baseline', 'ppo', 'quarter'])
    for key, sl in [('push', slice(32)), ('static', slice(32, 48))]:
        base, full, quarter = zip(*sets[sl], strict=True)
        metrics = compare(base, quarter, full)
        shared = [r for r in sets[sl] if all(m['success'] for m in r)]
        summary[key] = dict(success=[sum(m['success'] for m in group) for group in (base, full, quarter)],
                            shared=len(shared), wins_quarter=metrics['wins'], losses_quarter=metrics['losses'],
                            squeeze_N=[float(np.mean([m[i]['final_mean_N'] for m in shared]))
                                       for i in range(3)] if shared else [])
    print(summary, flush=True)
    write(args.output, dict(**summary, rows=sets))


if __name__ == '__main__':
    main()
