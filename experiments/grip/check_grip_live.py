"""Check full-cycle transfer attempts separately from the short PPO training plant."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.feedback.audit_feedback import assess
from experiments.grip.grip_env import LIMIT
from experiments.grip.grip_ppo import FOLDER, digest, write


def inspect(folder, seed, sharpness, gain, fingerprint):
    row = json.loads((folder/'result.json').read_text())
    if row['policy'] != 'transformer' or row['seed'] != seed or row.get('motor_gain', 1.) != sharpness:
        raise ValueError(f'Unexpected model/reset in {folder}')
    identity = row.get('grip_policy')
    if gain:
        if identity['sha256'] != fingerprint or identity.get('gain', 1.) != gain:
            raise ValueError('Different PPO policy')
    elif identity is not None:
        raise ValueError('Unrequested residual in control')
    metrics = assess(folder)
    with np.load(folder/'world.npz') as w, np.load(folder/'telemetry.npz') as t:
        if gain:
            correction = w['grip_delta']
            if not np.isfinite(correction).all() or (abs(correction) > gain*LIMIT+1e-8).any():
                raise ValueError('Residual out of bounds')
        q = t['desired']
        jumps = abs(np.diff(q, axis=0)).max(1)
        stats = dict(success=row['task_success'], review=metrics['contact']['review'],
                     failure=row.get('failure'), wait_ms=row['wait_ms'], samples=row['samples'],
                     dose=row['dose'], max_step_mrad=float(1000*jumps.max()),
                     max_step_ms=int(jumps.argmax()+1), lift_mm=metrics['lift_mm'],
                     button_mm=metrics['travel_mm'], grip_gain=gain, motor_gain=sharpness,
                     max_grip_delta_mrad=float(1000*abs(correction).max()) if gain else 0.,
                     mean_grip_6_7_N=float(w['grip_n'][6000:7000].sum(1).mean()) if len(q) >= 7000 else None)
    return row, stats


def check(root):
    torch.set_num_threads(1)
    fingerprint = digest(root/'policy_0080.pt')
    results = {}
    for group, seed, trials in [('full', 671462, [('base', 1, 0), ('ppo', 1, 1), ('quarter', 1, .25), ('sharp', 4, .25)]),
                                ('fresh', 604907, [('control', 4, 0), ('sharp', 4, .25)])]:
        results[group] = {}
        for mode in ('clean', 'xy'):
            reference = None
            for name, sharp, gain in trials:
                stem = f'{mode}_{name}'
                row, score = inspect(root/group/stem, seed, sharp, gain, fingerprint)
                if reference is None:
                    reference = row
                for key in ('scene', 'push', 'hand_fault_ms', 'station', 'models', 'suite', 'fusion'):
                    if row.get(key) != reference.get(key):
                        raise ValueError(f'Mismatched {key} in {group}/{stem}')
                results[group][stem] = score
                print(group, stem, score['success'], score['samples'], score['failure'])
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=FOLDER)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    results = check(args.root)
    if args.output:
        write(args.output, results)
