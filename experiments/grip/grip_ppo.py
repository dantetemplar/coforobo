"""Train a ten-axis wrist/hand residual on free-tool contact, independently of the barista actor."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import json
from multiprocessing import get_context
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal

from experiments.grip.grip_env import BANK, BEGIN, END, PERIOD, SCENE, TRAIN, VALID, TEST, GripEnv, sample
from experiments.common.policy import OUT
from experiments.ppo.ppo import gae, update

FOLDER = OUT/'grasp_ppo_01'
SEED = 374107
VALID_SEED = 840122
TEST_SEED = 921473


def mlp(width):
    return nn.Sequential(nn.Linear(93, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, width))


class GripNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = mlp(10)
        self.critic = mlp(1)
        nn.init.zeros_(self.actor[-1].weight)
        nn.init.zeros_(self.actor[-1].bias)
        self.log_std = nn.Parameter(torch.full((10,), -1.65))

    def distribution(self, x):
        return Normal(self.actor(x), self.log_std.clamp(-2.6, -1.1).exp())


def verdict(metrics, failure):
    height, tilt, airborne, pressure, slip = metrics.T
    if not failure:
        if len(height) != END-BEGIN or not (airborne[-300:] > 0).all() or height[-300:].min() <= .110:
            failure = 'incomplete lift'
        elif tilt[-300:].max() > 3.:
            failure = 'tilt'
        elif slip[-300:].max() > 3.:
            failure = 'slip'
    return dict(success=not failure, failure=failure, samples=len(height),
                lift_mm=float(height[-1]*1000), tilt_deg=float(tilt[-1]), slip_mm=float(slip[-1]),
                peak_N=float(pressure.max()), final_mean_N=float(pressure[-300:].mean()))


@torch.no_grad()
def episode(env, net, case, *, train=False, capture=False, mute=False):
    obs = env.reset(case)
    xs, actions, logps, values, rewards, records = [], [], [], [], [], []
    while obs is not None:
        if mute:
            obs[50:83] = 0.
        x = torch.from_numpy(obs)
        distribution = net.distribution(x)
        action = distribution.sample() if train else distribution.mean
        obs, gain, trace = env.step(action.numpy(), capture)
        xs.append(x.numpy())
        actions.append(action.numpy())
        logps.append(distribution.log_prob(action).sum().item())
        values.append(net.critic(x).item())
        rewards.append(gain)
        records.append(trace)
    measurements = np.concatenate(records)
    result = verdict(measurements, env.failure)
    rewards[-1] += 3. if result['success'] else -3.
    result.update(case=asdict(case), reward=float(sum(rewards)), decisions=len(xs))
    advantages = gae(rewards, values, gamma=.985, lam=.96)
    batch = dict(obs=np.array(xs), actions=np.array(actions), old_logp=np.array(logps),
                 advantages=advantages, returns=values+advantages)
    if capture:
        qpos, ctrl, force = map(np.array, zip(*env.trace, strict=True))
        batch.update(qpos=qpos, ctrl=ctrl, external_N=force, measurements=measurements,
                     rewards=np.array(rewards), dt=.001, period_ms=PERIOD)
    return result, batch


# A process owns its MuJoCo model. Reload identical policy weights for each on-policy batch.
_ENV = _NET = None


def worker(job):
    global _ENV, _NET
    state, case, noise_seed, train, mute, output = job
    if _ENV is None:
        torch.set_num_threads(1)
        _ENV, _NET = GripEnv(), GripNet().eval()
    _NET.load_state_dict(state)
    torch.manual_seed(noise_seed)
    result, batch = episode(_ENV, _NET, case, train=train, mute=mute, capture=output is not None)
    if output is not None:
        with output.open('xb') as f:
            np.savez_compressed(f, **batch)
    return result, batch if train else None


def write(path, data):
    with path.open('x') as out:
        json.dump(data, out, indent=2, allow_nan=False)


def snapshot(folder, step, agent, opt, samples):
    dest = folder/f'policy_{step:04d}.pt'
    tmp = dest.with_suffix('.partial')
    with tmp.open('xb') as f:
        torch.save(dict(model=agent.state_dict(), iteration=step, samples=samples,
                        optimizer=opt.state_dict(), rng=torch.get_rng_state()), f)
    tmp.rename(dest)


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def evaluate(pool, folder, agent, step, cases, split, mute=False):
    marker = f'{split}_{step:04d}'+('_muted' if mute else '')
    jobs = [(agent.state_dict(), case, 0, False, mute,
             folder/f'{marker}_{i:03d}.npz' if split == 'test' else None) for i, case in enumerate(cases)]
    rows = [r for r, _ in pool.map(worker, jobs)]
    stats = dict(name=marker, n=len(rows), passed=sum(r['success'] for r in rows),
                 mean_reward=float(np.mean([r['reward'] for r in rows])))
    write(folder/(marker+'.json'), dict(**stats, rows=rows))
    print(stats, flush=True)


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    folder = args.output.resolve()
    folder.mkdir(exist_ok=False, parents=True)
    net = GripNet()
    opt = torch.optim.Adam([dict(params=net.actor.parameters(), lr=2e-4),
                            dict(params=net.critic.parameters(), lr=1e-3),
                            dict(params=[net.log_std], lr=2e-4)], eps=1e-5)
    base = GripNet().eval()
    base.load_state_dict(net.state_dict())
    snapshot(folder, 0, net, opt, 0)
    config = dict(seed=SEED, val_seed=VALID_SEED, test_seed=TEST_SEED, updates=args.updates,
                  batch=args.batch, start=BEGIN, end=END, step=PERIOD, scene=digest(SCENE),
                  sources={s: digest(BANK/s/'world.npz') for s in TRAIN+VALID+TEST})
    write(folder/'config.json', config)
    samples = 0
    validation = [sample(VALID_SEED, i, VALID, push=i < 12) for i in range(16)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        evaluate(pool, folder, base, 0, validation, 'validation')
        for step in range(1, args.updates+1):
            if (folder/'STOP').exists():
                return
            start = time.monotonic()
            offset = (step-1)*args.batch
            cases = [sample(SEED, i, TRAIN, push=(i+step) % 4 != 0) for i in range(offset, offset+args.batch)]
            jobs = [(net.state_dict(), case, 10000000+offset+i, True, False, None) for i, case in enumerate(cases)]
            rows, batches = zip(*pool.map(worker, jobs))
            stats = update(net, opt, batches)
            samples += stats['transitions']
            stats.update(step=step, samples=samples, passed=sum(r['success'] for r in rows),
                         reward=float(np.mean([r['reward'] for r in rows])), seconds=round(time.monotonic()-start, 3))
            write(folder/f'train_{step:04d}.json', dict(**stats, rows=rows))
            snapshot(folder, step, net, opt, samples)
            print(json.dumps(stats), flush=True)
            if step % 20 == 0 or step == args.updates:
                evaluate(pool, folder, net, step, validation, 'validation')
        # Never choose a checkpoint by test performance. Same conditions in all three modes.
        cases = [sample(TEST_SEED, i, TEST, push=i < 32, nominal=i >= 48) for i in range(52)]
        for model, step, mute in [(base, 0, False), (net, args.updates, False), (net, args.updates, True)]:
            if (folder/'STOP').exists():
                return
            evaluate(pool, folder, model, step, cases, 'test', mute)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, default=FOLDER)
    p.add_argument('--updates', type=int, default=80)
    p.add_argument('--batch', type=int, default=24)
    p.add_argument('--workers', type=int, default=6, choices=range(1, 9))
    args = p.parse_args()
    if args.updates < 1 or args.batch < 4:
        p.error('Positive updates and at least four episodes required')
    train(args)
