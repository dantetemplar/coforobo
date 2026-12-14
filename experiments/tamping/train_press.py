"""Imitation of a physical stop decision; training labels stay outside the deployed policy."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from experiments.tamping.press_net import PERIOD, PressureHistory, Release

TRAIN = (713841, 713842, 892714)
VALID = 502111


def records(folder, seed):
    paths = sorted((folder/f'sample_{seed}').glob('*.npz'))
    if len(paths) != 12:
        raise ValueError('Incomplete training sweep')
    for path in paths:
        with np.load(path) as f:
            tau, cells, progress = f['tau'], f['touch'], f['progress']
            distance = f['distance_mm']
        state = PressureHistory()
        features = np.array([state.read(a, b) for a, b in zip(tau, cells, strict=True)])
        # Label the onset of braking, allowing for continued compaction during deceleration.
        stop = (progress.mean(1) >= .88) & (progress.min(1) >= .80)
        yield features[::PERIOD], stop[::PERIOD], progress[::PERIOD].mean(1), distance[::PERIOD]


def evaluate(model, rows, mode):
    errors, at, travel = [], [], []
    for x, y, compression, mm in rows:
        x = x.copy()
        if mode != 'live':
            mask = np.tile(np.arange(20) >= 14, 2)
            if mode == 'freeze_tau':
                mask = ~mask
            x[:, mask] = x[0, mask]
        hits = np.flatnonzero(model.logits(x).argmax(1))
        if hits.size:
            i = hits[0]
            errors.append(abs(i-y.argmax())*PERIOD)
            at.append(compression[i])
            travel.append(mm[i])
    result = dict(stops=len(errors), attempts=len(rows))
    if errors:
        result.update(mae_ms=float(np.mean(errors)), mean_fraction=float(np.mean(at)),
                      range=[float(min(at)), float(max(at))], decision_mm=np.round(travel, 3).tolist())
    return result


def train(folder, output):
    output.mkdir(exist_ok=False)
    torch.manual_seed(5161)
    torch.set_num_threads(1)
    samples = [row for seed in TRAIN for row in records(folder, seed)]
    x, stop = [np.concatenate([r[j] for r in samples]) for j in (0, 1)]
    mu, scale = x.mean(0), x.std(0).clip(.01)
    source = torch.tensor(((x-mu)/scale).clip(-5., 5.), dtype=torch.float32)
    label = torch.tensor(stop, dtype=torch.long)
    net = nn.Sequential(nn.Linear(40, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh(), nn.Linear(16, 2))
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003)
    for _ in range(65):
        for ids in torch.randperm(len(x)).split(256):
            inputs = source[ids]
            logits = net(inputs + .025*torch.randn_like(inputs))
            loss = nn.functional.cross_entropy(logits, label[ids])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    layers = {k+str(i): param.detach().numpy() for i, layer in enumerate(net[::2])
              for k, param in [('w', layer.weight), ('b', layer.bias)]}
    path = output/'release.npz'
    with path.open('xb') as f:
        np.savez(f, mu=mu, scale=scale, **layers)
    validation = list(records(folder, VALID))
    model = Release(path)
    stats = dict(train_resets=TRAIN, held_out=VALID, strokes=len(samples), samples=len(x),
                 parameters=sum(p.numel() for p in net.parameters()), positives=int(stop.sum()),
                 validation={k: evaluate(model, validation, k) for k in ('live', 'freeze_tau', 'freeze_touch')})
    with (output/'fit.json').open('x') as out:
        json.dump(stats, out, indent=2)
    print(stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    train(args.folder, args.output)
