"""Copy a MotorField archive with one runtime constant changed; no refit."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

ALLOWED = {'center_gain', 'stiffness', 'damping', 'lateral_k', 'lateral_d', 'lateral_start', 'lateral_stop'}


def descent_axis(data):
    """Principal direction of the demonstrated right-in-left wrist path, 44.5-47 s."""
    frames = len(data['center_T'])
    inverse = np.argsort(np.random.default_rng(349).permutation(frames))
    path = data['center_T'][inverse][445:470, :3]
    _, _, vt = np.linalg.svd(path - path.mean(0))
    return vt[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    parser.add_argument('--set', nargs=2, action='append', required=True, metavar=('KEY', 'VALUE'))
    args = parser.parse_args()
    with np.load(args.source, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    for key, value in args.set:
        if key not in ALLOWED:
            raise ValueError(f'Not a runtime constant: {key}')
        data[key] = np.asarray(float(value))
    if 'lateral_k' in data and 'center_axis' not in data:
        data['center_axis'] = descent_axis(data)
    if 'lateral_start' in data:
        frames = len(data['center_T'])
        index = np.arange(frames)[np.random.default_rng(349).permutation(frames)]
        stop = float(data.get('lateral_stop', frames))
        data['lateral_mask'] = ((index >= float(data['lateral_start'])) & (index < stop)).astype('f')
    with args.target.open('xb') as f:
        np.savez_compressed(f, **data)
    print(hashlib.sha256(args.target.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
