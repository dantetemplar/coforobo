"""Fine-tune a fixed native checkpoint in Wbc-H2-Pickup using full Warp episodes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from experiments.common.barista import VERSION, condition
from experiments.common.policy import OUT, ROOT
from experiments.ppo.ppo import Agent, update
from experiments.ppo.train_full import DEFAULT, checkpoint, fingerprints, write_json

WARP = OUT/'barista_warp_02'


def one(task):
    folder, path, seed, suite, noise_seed, mode = task
    pose, impulse = condition(seed, 0, suite)
    if impulse:
        ms, x, y = impulse
        impulse = [round(ms/20)*20, x*1.25, y*1.25]  # 25 ms -> 20 ms, same impulse
    job = dict(criterion=VERSION, checkpoint=str(path), seed=seed, scene=pose.tolist(), push=impulse,
               noise_seed=noise_seed, mode=mode, suite=suite)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder/'result.json'
    manifest = folder/'condition.json'
    if manifest.exists() and json.loads(manifest.read_text()) != job:
        raise ValueError('Refusing to mix different jobs')
    if not dest.exists():
        if (folder/'run.log').exists():
            raise FileExistsError(f'Preserve interrupted rollout separately before resuming: {folder}')
        write_json(manifest, job)
        env = dict(os.environ, MUJOCO_GL='egl', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        with (folder/'run.log').open('x') as out:
            subprocess.run([str(ROOT/'wbc/.venv/bin/python'), '-u', '-m', 'experiments.ppo.ppo_warp', str(folder)],
                           cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, check=True, timeout=2400)
    record = json.loads(dest.read_text())
    if any(record[k] != v for k, v in job.items()):
        raise ValueError('Invalid rollout metadata')
    batch = None
    if mode == 'train':
        with np.load(folder/'batch.npz', allow_pickle=False) as data:
            batch = dict(data)
    return record, batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=WARP)
    parser.add_argument('--initial', type=Path, default=DEFAULT/'policy_0001.pt')
    parser.add_argument('--updates', type=int, default=4)
    parser.add_argument('--workers', type=int, choices=[1, 2], default=2)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.updates < 1:
        parser.error('Positive number of updates required')
    torch.set_num_threads(1)
    torch.manual_seed(18762)
    folder = args.output.resolve()
    agent = Agent()
    opt = torch.optim.Adam([dict(params=agent.actor.parameters(), lr=3e-5),
                            dict(params=agent.critic.parameters(), lr=5e-4),
                            dict(params=[agent.log_std], lr=3e-5)], eps=1e-5)
    config = dict(criterion=VERSION, initial=str(args.initial.resolve()), mass_g=380, backend='Wbc-H2-Pickup',
                  updates=args.updates, frozen=fingerprints())
    path = args.initial
    if args.resume:
        path = folder/json.loads((folder/'latest.json').read_text())['checkpoint']
    init = torch.load(path, weights_only=True, map_location='cpu')
    if (init['config'].get('criterion') != VERSION or init['config']['frozen'] != config['frozen']
            or init['config']['mass_g'] != 380):
        raise ValueError('Frozen perception, controller or mass mismatch')
    agent.load_state_dict(init['model'])
    if args.resume:
        if init['config'] != config:
            raise ValueError('Different Warp schedule')
        first, total = init['iteration'], init['samples']
        opt.load_state_dict(init['optimizer'])
        torch.set_rng_state(init['rng'])
    else:
        folder.mkdir(parents=True, exist_ok=False)
        first, total = 0, 0
        write_json(folder/'config.json', config)
        checkpoint(folder, 0, agent, opt, config, 0)
    with ThreadPoolExecutor(args.workers) as pool:
        def pair(mode, step, seed):
            print('start', mode, step, seed, flush=True)
            path = folder/f'policy_{step:04d}.pt'
            jobs = [(folder/f'{mode}_{step:04d}_{suite}', path, seed, suite, 100*seed+i, mode)
                    for i, suite in enumerate(('push', 'stationary'))]
            return list(pool.map(one, jobs))

        for i in range(first, args.updates):
            if (folder/'STOP').exists():
                return
            start = time.monotonic()
            rows, batches = zip(*pair('train', i, 4100000+i))
            stats = update(agent, opt, batches)
            total += stats['transitions']
            stats.update(step=i+1, total=total, seconds=round(time.monotonic()-start, 2),
                         completed=sum(r['task_success'] for r in rows), reviews=sum(r['contact']['review'] for r in rows),
                         mean_reward=float(np.mean([r['reward'] for r in rows])))
            write_json(folder/f'train_{i+1:04d}.json', dict(**stats, trials=rows))
            checkpoint(folder, i+1, agent, opt, config, total)
            print(json.dumps(stats), flush=True)
        # Unseen pair, deterministic before/after. Never used for an update.
        for step in (0, args.updates):
            if (folder/'STOP').exists():
                return
            rows = [r for r, _ in pair('test', step, 992781)]
            write_json(folder/f'test_{step:04d}.json', rows)
            print('test', step, sum(r['task_success'] for r in rows), '/', len(rows), flush=True)


if __name__ == '__main__':
    main()
