"""Frozen student evaluation. No training callbacks, retries or fallback to the teacher."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from experiments.common.demo import add_options, demonstrate
from experiments.common.feedback_trial import trial
from experiments.feedback.grasp import HandFault
from experiments.feedback.moving import Translation
from experiments.transformer.student import Student
from experiments.common.policy import OUT

FOLDER = OUT/'student_01'


def stress(seed, index, clean, varied):
    start, duration = 5750, 600
    freeze, release = 4700, 5460 if index % 2 == 0 else 5550
    if varied:
        rng = np.random.default_rng([seed, index, 42])
        start = int(rng.integers(5380, 6150))
        duration = int(rng.integers(440, 810))
        freeze = int(rng.integers(4580, 4750))
        release = int(rng.integers(5320, 5630))
    return (Translation(1 if index % 2 == 0 else -1, not clean, start, duration),
            None if clean else HandFault(freeze, release))


@dataclass(frozen=True)
class FreeSlide:
    """Independent XY offsets, including diagonals, without giving either endpoint to the actor."""
    start: int
    duration: int
    destination: tuple
    moving: bool = True

    def path(self, scene):
        u = np.clip((np.arange(28200)-self.start)/self.duration, 0., 1.)[:, None]
        blend = u**3*(10.-15.*u+6.*u**2)
        return scene[3:]+blend*(np.array(self.destination)-scene[3:])


def challenge(seed, index):
    rng = np.random.default_rng([seed, index, 703])
    start = int(rng.integers(7100, 8500) if index % 2 else rng.integers(3000, 5800))
    return FreeSlide(start, int(rng.integers(400, 900)), tuple(rng.uniform(-.006, .006, 2)))


def run(case):
    root, folder, seed, index, mode, varied = case
    torch.set_num_threads(1)
    clean = mode == 'clean'
    ablate = mode if mode.startswith('no_') else None
    policy = Student(root, ablation=ablate)
    motion, fault = stress(seed, index, clean, varied)
    if mode == 'xy':
        motion = challenge(seed, index)
    name = f'{index:02d}_{mode}'
    trial((folder, index, 'stationary' if clean else 'push', True, name), seed=seed,
          student=policy, fixture=motion, fault=fault)
    outcome = json.loads((folder/name/'result.json').read_text())
    print(name, outcome['task_success'], outcome['wait_ms'], outcome.get('failure'), flush=True)
    return outcome


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=FOLDER)
    single = p.add_mutually_exclusive_group()
    add_options(single)
    p.add_argument('--output', type=Path)
    p.add_argument('--seed', type=int)
    single.add_argument('--audit', type=Path, help='Replay one completed attempt without starting any trials')
    p.add_argument('--varied', action='store_true', help='Randomize plant disturbance timing across pairs')
    p.add_argument('--count', type=int, choices=range(1, 13), default=2)
    p.add_argument('--workers', type=int, choices=range(1, 5), default=3)
    p.add_argument('--modes', nargs='+',
                   choices=['clean', 'combined', 'no_visual_update', 'no_hold', 'no_pickup_update', 'xy'],
                   default=['combined', 'clean'])
    args = p.parse_args()
    if args.demo or args.stress_demo:
        demonstrate(args, 'student', Student,
                    lambda folder, seed, mode: run((args.root, folder, seed, 0, mode, True)))
        raise SystemExit(0)
    if args.audit:
        from experiments.feedback.audit_feedback import replay
        metrics = replay(args.audit, student_root=args.root)
        with (args.audit/'replay.json').open('x') as out:
            json.dump(metrics, out, indent=2, allow_nan=False)
        print(metrics)
        raise SystemExit(0)
    if args.output is None or args.seed is None:
        p.error('Choose an unused --output directory and explicit --seed')
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(args.root, args.output, args.seed, i, mode, args.varied)
            for i in range(args.count) for mode in args.modes]
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        list(pool.map(run, jobs))
