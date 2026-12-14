"""Full 380 g pickup-to-return residual PPO. One synchronized update per batch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import torch

from experiments.common.barista import VERSION
from experiments.common.fusion import WEIGHTS
from experiments.common.policy import OUT, ROOT
from experiments.ppo.ppo import Agent, update
from experiments.ppo.rollout import collect

DEFAULT = OUT/'barista_ppo_02'
VALIDATION = 832015
TEST = 963177


def fingerprints(*, legacy=False):
    paths = [ROOT / s for s in ('out/dino_chunks.pt', 'out/dino_history.npy',
             'out/night/stream_v1.pt', 'out/night/wrist_observer_v1.npz', 'out/pickup.xml',
             'out/wbc_pickup_h2.xml', 'data/dino/dinov2_vits14_pretrain.pth')]
    if legacy:
        paths.append(ROOT/'out/policy_referee.npz')
    result = {}
    for path in [*paths, WEIGHTS]:
        with path.open('rb') as f:
            result[str(path.relative_to(ROOT))] = hashlib.file_digest(f, 'sha256').hexdigest()
    return result


def train_cases(iteration, batch_size):
    if batch_size % 2:
        raise ValueError('Need complete push/stationary pairs')
    for i in range(batch_size//2):
        for suite in ('push', 'stationary'):
            yield 3000000+iteration, i, suite


def eval_cases(seed):
    for i in range(2 if seed == VALIDATION else 4):
        for suite in ('push', 'stationary'):
            yield seed, i, suite


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
    tmp.replace(path)


def checkpoint(folder, step, agent, optimizer, config, samples):
    path = folder / f'policy_{step:04d}.pt'
    tmp = path.with_suffix('.partial')
    torch.save(dict(iteration=step, samples=samples, config=config, model=agent.state_dict(),
                    optimizer=optimizer.state_dict(), rng=torch.get_rng_state()), tmp)
    tmp.replace(path)
    write_json(folder/'latest.json', dict(checkpoint=path.name, iteration=step, samples=samples))


def evaluate(pool, folder, agent, step, seed):
    label = 'validation' if seed == VALIDATION else 'test'
    dest = folder/f'{label}_{step:04d}.json'
    if dest.exists():
        return
    tasks = [(agent.state_dict(), seed, i, suite, 11000+i, label) for _, i, suite in eval_cases(seed)]
    rows = [r for r, _ in pool.map(collect, tasks)]
    write_json(dest, rows)
    print(label, step, VERSION, sum(r['task_success'] for r in rows), '/', len(rows), flush=True)


def train(args):
    folder = args.output.resolve()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    agent = Agent()
    optimizer = torch.optim.Adam([dict(params=agent.actor.parameters(), lr=5e-5),
                                  dict(params=agent.critic.parameters(), lr=5e-4),
                                  dict(params=[agent.log_std], lr=5e-5)], eps=1e-5)
    config = dict(criterion=VERSION, seed=args.seed, batch=args.episodes, eval_every=args.eval_every,
                  mass_g=380, dt=.001, feedback_period_ms=100, frozen=fingerprints())
    if args.resume:
        latest = json.loads((folder/'latest.json').read_text())
        saved = torch.load(folder/latest['checkpoint'], map_location='cpu', weights_only=True)
        if saved['config'] != config:
            raise ValueError('Frozen weights, scene or rollout configuration changed')
        agent.load_state_dict(saved['model'])
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['rng'])
        first, total = saved['iteration'], saved['samples']
    else:
        folder.mkdir(parents=True, exist_ok=False)
        first, total = 0, 0
        write_json(folder/'config.json', dict(**config, workers=args.workers, updates=args.updates,
                                            validation_seed=VALIDATION, test_seed=TEST))
        checkpoint(folder, first, agent, optimizer, config, total)
    print('start', first, 'target', args.updates, 'workers', args.workers, flush=True)
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        for step in range(first+1, args.updates+1):
            if (folder/'STOP').exists():
                print('Stopped between updates', flush=True)
                return
            start = time.monotonic()
            tasks = [(agent.state_dict(), seed, i, suite, args.seed+100*step+i, 'train')
                     for seed, i, suite in train_cases(step, args.episodes)]
            rows, episodes = zip(*pool.map(collect, tasks))
            stats = update(agent, optimizer, episodes)
            total += stats['transitions']
            stats.update(step=step, total=total, seconds=round(time.monotonic()-start, 2),
                         mean_reward=float(np.mean([r['reward'] for r in rows])),
                         completed=sum(r['task_success'] for r in rows),
                         reviews=sum(r.get('contact', {}).get('review', False) for r in rows))
            print(json.dumps(stats, allow_nan=False), flush=True)
            write_json(folder/f'train_{step:04d}.json', dict(**stats, trials=rows))
            checkpoint(folder, step, agent, optimizer, config, total)
            if (folder/'STOP').exists():
                print('Stopped after checkpoint', flush=True)
                return
            if step == 1 or step % args.eval_every == 0 or step == args.updates:
                baseline = Agent()
                baseline.load_state_dict(torch.load(folder/'policy_0000.pt', weights_only=True)['model'])
                evaluate(pool, folder, baseline, 0, VALIDATION)
                evaluate(pool, folder, agent, step, VALIDATION)
        if args.updates > 0 and not (folder/'STOP').exists():
            baseline = Agent()
            baseline.load_state_dict(torch.load(folder/'policy_0000.pt', weights_only=True)['model'])
            evaluate(pool, folder, baseline, 0, TEST)
            evaluate(pool, folder, agent, args.updates, TEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--seed', type=int, default=16407)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--episodes', type=int, default=4)
    parser.add_argument('--updates', type=int, default=32)
    parser.add_argument('--eval-every', type=int, default=8)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.episodes % 2 or not (1 <= args.workers <= 12 and 2 <= args.episodes <= 12 and args.updates >= 1 and args.eval_every >= 1):
        parser.error('Invalid training budget')
    train(args)
