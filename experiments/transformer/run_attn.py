"""Evaluate the direct Transformer actor, no Student or DINO motor bank fallback."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import torch

from experiments.transformer.attn_actor import TransformerActor
from experiments.common.demo import add_options, demonstrate
from experiments.common.feedback_trial import trial
from experiments.common.policy import OUT
from experiments.transformer.run_student import challenge, stress

DEFAULT = OUT/'transformer_01/v3'


def run(case):
    root, folder, seed, index, mode = case
    torch.set_num_threads(1)
    policy = TransformerActor(root)
    clean = mode == 'clean'
    motion, fault = stress(seed, index, clean, True)
    if mode == 'xy':
        motion = challenge(seed, index)
    name = f'{index:02d}_{mode}'
    trial((folder, index, 'stationary' if clean else 'push', True, name), seed=seed,
          student=policy, fixture=motion, fault=fault)
    row = json.loads((folder/name/'result.json').read_text())
    print(name, row['task_success'], row['wait_ms'], row.get('failure'), flush=True)
    return row


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=DEFAULT)
    p.add_argument('--seed', type=int)
    p.add_argument('--output', type=Path)
    single = p.add_mutually_exclusive_group()
    single.add_argument('--audit', type=Path, help='Reconstruct one successful rollout')
    add_options(single)
    p.add_argument('--count', type=int, choices=range(1, 13), default=1)
    p.add_argument('--workers', type=int, choices=range(1, 5), default=2)
    p.add_argument('--modes', nargs='+', choices=['clean', 'combined', 'xy'], default=['clean', 'xy'])
    args = p.parse_args()
    if args.demo or args.stress_demo:
        demonstrate(args, 'attn', TransformerActor,
                    lambda folder, seed, mode: run((args.root, folder, seed, 0, mode)))
        raise SystemExit(0)
    if args.audit:
        from experiments.feedback.audit_feedback import replay
        metrics = replay(args.audit, student_root=args.root)
        with (args.audit/'replay.json').open('x') as out:
            json.dump(metrics, out, indent=2, allow_nan=False)
        print(metrics)
        raise SystemExit(0)
    if args.seed is None or args.output is None:
        p.error('Choose an explicit --seed and unused --output directory')
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = [(args.root, args.output, args.seed, i, mode) for i in range(args.count) for mode in args.modes]
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        list(pool.map(run, jobs))
