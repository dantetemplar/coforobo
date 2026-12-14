"""Diagnostic retest of a known Warp failure and its matched stream control.

Each trial ends at refusal or after a lift (6.7 s). Neither is a full scored
cycle. Original results, including the collision, remain unchanged.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from coforobo.policies.grip_guard import replay
from coforobo.night.night_shift import NIGHT, ROOT, atomic

BASE = NIGHT / 'warp_9741'
TESTS = ('03_push_dino', '03_push_stream_v1')
ARCHIVE = NIGHT / 'guard_9741'


def run(directory):
    directory.mkdir(parents=True, exist_ok=False)
    for key in TESTS:
        job = json.loads((BASE / f'{key}.json').read_text())
        method = ['--dino'] if job['method'] == 'dino' else ['--stream', job['method']]
        cmd = [str(ROOT / 'wbc/.venv/bin/python'), '-u', '-m', 'coforobo.policies.policy_warp', *method,
               '--scene', *map(str, job['scene']), '--wrench', *map(str, job['disturbance']),
               '--relief-mm', '1', '--guard-grip', '--output', str(directory / f'{key}.npz')]
        print('Running', key, flush=True)
        env = dict(os.environ, MUJOCO_GL='egl', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2')
        with (directory / f'{key}.log').open('x') as out:
            proc = subprocess.run(cmd, cwd=ROOT, timeout=900, stdout=out, stderr=subprocess.STDOUT, env=env)
        atomic(directory / f'{key}.json', json.dumps(dict(command=cmd, returncode=proc.returncode), indent=2))
        print('Status:', proc.returncode, flush=True)


def inspect_trials(directory):
    """Check physical outcomes and report (including failed) command comparisons."""
    results = []
    for key in TESTS:
        job = json.loads((BASE / f'{key}.json').read_text())
        row = json.loads((directory / f'{key}.json').read_text())
        refused = key == '03_push_dino'
        suffix = '.partial.npz' if refused else '.npz'
        path = directory / (key+suffix)
        if path.with_name(key+('.npz' if refused else '.partial.npz')).exists():
            raise ValueError('Ambiguous trial archive')
        with np.load(path, allow_pickle=False) as data, np.load(BASE / path.name, allow_pickle=False) as old:
            np.testing.assert_array_equal(data['scene'], job['scene'])
            np.testing.assert_array_equal(data['disturbance'], job['disturbance'])
            if bool(data['guard_tripped']) != refused or row['returncode'] != int(refused):
                raise ValueError('Unexpected trial outcome')
            n = len(data['actions'])
            if refused:
                if (not bool(data['interrupted']) or not str(data['error']).startswith('Grip guard:')
                        or n >= 335 or replay(path) != n*20):
                    raise ValueError('Expected reproducible early grip refusal')
            elif n != 335 or replay(path) is not None or not data['picked'] or data['grip_n'][-1].min() <= .5:
                raise ValueError('Unverified control lift')
            # Diagnostic negatives stay on the mat; the matched positive must
            # lift freely. No contact with the grinder is expected in either.
            height = (data['basket_xyz'][:, 2].astype(float)-data['basket_xyz'][0, 2])*1000
            if not (np.isfinite(height).all() and (height.max() < 1 if refused else height[-1] > 110)
                    and data['fork_n'].max() == 0 and data['pad_n'].max() == 0 and data['dose'].max() == 0):
                raise ValueError('Unexpected motion or station interaction')
            drift = float(np.max(np.abs(data['actions']-old['actions'][:n])))
            if not np.isfinite(drift):
                raise ValueError('Invalid command trace')
            if not refused:
                for field in ('action_keys', 'stream_active', 'stream_locked', 'image_ms'):
                    np.testing.assert_array_equal(data[field], old[field][:len(data[field])])
            results.append(dict(method=job['method'], refused=refused, end_ms=n*20,
                                lift_mm=float(height[-1]), max_action_difference_rad=drift,
                                command_match=drift < .001))
    return results


def verify(directory):
    results = inspect_trials(directory)
    if not all(row['command_match'] for row in results):
        raise ValueError('Guarded commands diverged before stopping')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', type=Path, help='Run new simulations in a new directory, then verify')
    mode.add_argument('--verify', type=Path, default=ARCHIVE, help='Strict <1 mrad match to the original trials')
    mode.add_argument('--report', type=Path, help='Show outcomes including any failed command matches')
    args = parser.parse_args()
    if args.run:
        run(args.run.resolve())
    rows = inspect_trials(args.report) if args.report else verify(args.run or args.verify)
    print(json.dumps(rows, indent=2, allow_nan=False))
