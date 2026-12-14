"""On-policy training of one bimanual residual through the entire physical cycle."""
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
from experiments.common.feedback_trial import trial
from experiments.common.fusion import WEIGHTS
from experiments.ppo.joint_policy import JointActor, JointNet, batch
from experiments.common.policy import OUT, ROOT
from experiments.ppo.ppo import update
from experiments.ppo.rollout import rewards
from experiments.transformer.run_attn import DEFAULT as BASE
from experiments.transformer.run_student import challenge, stress
from experiments.ppo.train_full import checkpoint, write_json

DEFAULT = OUT/'joint_ppo_01'
SEED = 275161
TEST_SEED = 918431


def frozen():
    paths = [BASE/'actor.pt', BASE.parent/'vision.pt', OUT.parent/'pickup.xml', OUT.parent/'wbc_pickup_h2.xml',
             OUT.parent/'night/wrist_observer_v1.npz', WEIGHTS, ROOT/'data/dino/dinov2_vits14_pretrain.pth']
    result = {}
    for path in paths:
        with path.open('rb') as f:
            result[str(path.relative_to(ROOT))] = hashlib.file_digest(f, 'sha256').hexdigest()
    return result


def joint_rewards(log, vectors, count, success):
    """Use the task referee, plus pressure, tilt and sudden command costs across the cycle."""
    result = rewards(log, vectors, count, success)
    if len(vectors):
        normal = log['grip_n'].sum(1)
        tilt = np.arccos(np.clip(1.-2.*np.square(log['qpos'][:, 57:59]).sum(1), -1., 1.))
        energy = .000004*normal**2 + .01*np.minimum((tilt/np.deg2rad(3.))**2, 4.)
        np.add.at(result, np.arange(len(energy))//100, -energy/100.)
        rise = np.diff(np.maximum.accumulate(normal), prepend=0.)
        np.add.at(result, np.arange(len(rise))//100, -.008*rise)
        jumps = np.abs(np.diff(log['ctrl'][:, 17:45], axis=0)).max(1)
        np.add.at(result, (np.arange(len(jumps))+1)//100, -.002*np.minimum((jumps/.03)**2, 4.))
    return result


def collect(job):
    weights, seed, index, mode, noise, destination, policy_path = job
    torch.set_num_threads(1)
    net = JointNet()
    net.load_state_dict(weights)
    explore = destination is None
    actor = JointActor(BASE, net, explore=explore, checkpoint=policy_path)
    torch.manual_seed(noise)
    clean = mode == 'clean'
    _, fault = stress(seed, index, clean, True)
    fixture = None if clean else challenge(seed, index)
    folder = None if explore else destination.parent
    stem = 'train' if explore else destination.name
    row, log, vectors = trial((folder, index, 'stationary' if clean else 'push', True, stem),
                              student=actor, seed=seed, fixture=fixture, fault=fault, collect=True, capture=not explore)
    gain = joint_rewards(log, vectors, len(actor.records), row['task_success'])
    pooled = log['grip_n'].sum(1)
    row.update(mode=mode, noise=noise, return_total=float(gain.sum()), steps=len(actor.records),
               transitions=len(actor.samples), max_squeeze_N=float(pooled.max()),
               mean_active_squeeze_N=float(pooled[pooled > .5].mean()) if (pooled > .5).any() else 0.)
    return row, batch(actor.samples, gain) if explore else None


def evaluate(pool, folder, step, count):
    path = folder/f'policy_{step:04d}.pt'
    state = torch.load(path, weights_only=True, map_location='cpu')['model']
    jobs = [(state, TEST_SEED, i, mode, i, folder/f'test_{step:04d}_{i:02d}_{mode}', path)
            for i in range(count) for mode in ('clean', 'xy')]
    rows = [r for r, _ in pool.map(collect, jobs)]
    write_json(folder/f'test_{step:04d}.json', rows)
    print('test', step, sum(r['task_success'] for r in rows), '/', len(rows), flush=True)


def train(args):
    folder = args.output.resolve()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    agent = JointNet()
    opt = torch.optim.Adam([dict(params=agent.actor.parameters(), lr=5e-5),
                            dict(params=agent.critic.parameters(), lr=5e-4),
                            dict(params=[agent.log_std], lr=3e-5)], eps=1e-5)
    config = dict(seed=SEED, mass_g=380, dt=.001, batch=args.episodes, updates=args.updates,
                  criterion=VERSION, test_seed=TEST_SEED, test_pairs=args.test_pairs, frozen=frozen())
    if args.resume:
        latest = json.loads((folder/'latest.json').read_text())
        saved = torch.load(folder/latest['checkpoint'], weights_only=True, map_location='cpu')
        if saved['config'] != config:
            raise ValueError('Different schedule or frozen models')
        agent.load_state_dict(saved['model'])
        opt.load_state_dict(saved['optimizer'])
        first, total = saved['iteration'], saved['samples']
        torch.set_rng_state(saved['rng'])
    else:
        folder.mkdir(parents=True, exist_ok=False)
        first, total = 0, 0
        write_json(folder/'config.json', config)
        checkpoint(folder, 0, agent, opt, config, 0)
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        for step in range(first+1, args.updates+1):
            if (folder/'STOP').exists():
                return
            print('start', step, flush=True)
            before = time.monotonic()
            jobs = [(agent.state_dict(), SEED+step, i, mode, 120000*step+2*i+j, None, None)
                    for i in range(args.episodes//2) for j, mode in enumerate(('clean', 'xy'))]
            rows, episodes = zip(*pool.map(collect, jobs))
            actor_before = agent.actor[-1].weight.detach().clone()
            stats = update(agent, opt, episodes)
            changes = (agent.actor[-1].weight.detach()-actor_before).reshape(4, 7, -1)
            total += stats['transitions']
            stats.update(step=step, total=total, seconds=round(time.monotonic()-before, 2),
                         reward=float(np.mean([r['return_total'] for r in rows])),
                         passed=sum(r['task_success'] for r in rows),
                         max_weight_change=changes.abs().amax(dim=(1, 2)).tolist())
            write_json(folder/f'train_{step:04d}.json', dict(**stats, trials=rows))
            checkpoint(folder, step, agent, opt, config, total)
            print(json.dumps(stats), flush=True)
        for step in (0, args.updates):
            if (folder/'STOP').exists():
                return
            if not (folder/f'test_{step:04d}.json').exists():
                evaluate(pool, folder, step, args.test_pairs)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=DEFAULT)
    p.add_argument('--workers', type=int, default=4, choices=range(1, 7))
    p.add_argument('--updates', type=int, default=6)
    p.add_argument('--episodes', type=int, choices=range(2, 13, 2), default=4)
    p.add_argument('--test-pairs', type=int, choices=range(1, 13), default=2)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.updates < 1:
        p.error('Positive update count required')
    train(args)
