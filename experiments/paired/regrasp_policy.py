"""Short causal BC: choose continue / reopen and turn / reopen and translate."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.common.cell_teacher import save

MODES = ('touch', 'motors', 'fusion')


def features(history, mode):
    if history.shape != (20, 54) or not np.isfinite(history).all():
        raise ValueError('Expected 20 bins of finger feedback')
    # Integrated pressure in the last 400 ms and the order in which the fingers loaded.
    taxels = np.sqrt(np.maximum(0., history[:, 21:]))
    motors = history[:, :21]*np.repeat([20., .5, 1.], 7)
    if mode == 'touch':
        return taxels.ravel()
    if mode == 'motors':
        return motors.ravel()
    if mode == 'fusion':
        return np.r_[motors.ravel(), taxels.ravel()]
    raise ValueError('Unknown modality')


class Actor:
    def __init__(self, path):
        with np.load(path) as src:
            self.params = dict(src)

    def __call__(self, history):
        result = {}
        for mode in MODES:
            x = features(history, mode)-self.params[mode+'_mean']
            result[mode] = int((x @ self.params[mode+'_weight']).argmax())-1
        return result


def fit(root, output):
    from experiments.paired.regrasp_study import TRAIN
    histories, labels = [], []
    excluded = []
    for i in TRAIN:
        folder = root/str(i)
        report = json.loads((folder/'results.json').read_text())
        inputs = np.load(folder/'input.npz')['features']
        for row, obs in zip(report['rows'], inputs, strict=True):
            if row['mode'] != 'teacher' or row['choice'] != row['label']:
                raise ValueError('Not demonstrations')
            if not row['success']:
                excluded.append([i, row['sign'], row['failure']])
                continue
            histories.append(obs)
            labels.append(row['choice'])
    output.mkdir(exist_ok=False, parents=True)
    if set(labels) != {-1, 0, 1}:
        raise ValueError('Missing action')
    params = {}
    y = np.eye(3)[np.array(labels)+1]
    y -= y.mean(0)
    for mode in MODES:
        x = np.stack([features(h, mode) for h in histories]).astype(float)
        params[mode+'_mean'] = x.mean(0)
        x -= params[mode+'_mean']
        gram = x @ x.T
        params[mode+'_weight'] = x.T @ np.linalg.solve(gram+.02*np.eye(len(gram))*np.trace(gram)/len(gram), y)
    path = output/'actor.npz'
    with path.open('xb') as f:
        np.savez(f, **params)
    actor = Actor(path)
    results = dict(eligible=len(labels), excluded=excluded, counts=np.bincount(np.array(labels)+1).tolist(),
                   in_sample={k: sum(actor(h)[k] == label for h, label in zip(histories, labels, strict=True)) for k in MODES})
    save(output/'fit.json', results)
    print(results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    fit(args.folder, args.output)
