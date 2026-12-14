"""Frozen binocular DINO and causal robot features for a paired offline BC probe."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from coforobo.perception.dino_encoder import Dino, SHA256, digest
from experiments.common.cell_data import Episode

HORIZONS = np.array([5, 15, 25])  # 100/300/500 ms on the 20 ms target grid


def resize_pair(frames):
    return np.stack([cv2.resize(frame, (176, 144), interpolation=cv2.INTER_AREA) for frame in frames])


def project(encoder, rgb):
    projection = np.random.default_rng(4130).standard_normal((2*4*384, 128), dtype='f')/np.sqrt(2*4*384)
    y = encoder(np.stack(rgb))[:, -1].numpy().reshape(len(rgb), 2, 2, 5, 2, 6, 384)
    pools = y.mean(axis=(3, 5)).reshape(len(rgb), -1)
    return pools @ projection


def features(cache, encoder, batch=8):
    report = json.loads((cache/'ready.json').read_text())
    if report['sha256'] != digest(cache/'data.npz'):
        raise ValueError('Altered IL data')
    dataset = Episode(cache/'data.npz')
    rgb, eyes, robot, actions, previous, ticks = [], [], [], [], [], []

    def flush():
        if rgb:
            eyes.extend(project(encoder, rgb))
            rgb.clear()

    for i, t in enumerate(dataset.decisions):
        x, y, valid = dataset.sample(i)
        if not valid[HORIZONS].all():
            continue
        rgb.append(resize_pair(x['rgb']))
        if len(rgb) == batch:
            flush()
        robot.append(x['sensors'][[0, 5, 9]].ravel())
        previous.append(x['previous'])
        actions.append(y[HORIZONS]-x['previous'][None])
        ticks.append(t)
    flush()
    if not len(ticks) or not np.isfinite(np.asarray(eyes)).all():
        raise ValueError('Bad visual features')
    with (cache/'probe.npz').open('xb') as f:
        np.savez_compressed(f, vision=np.asarray(eyes, dtype='f'), history=robot, prior=previous,
                            delta=actions, decision_ms=ticks, dino=SHA256, il=report['sha256'])
    print(cache, len(ticks), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', type=Path, nargs='+')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    net = Dino()
    if not args.cpu:
        net.accelerate(graph=False)
    for folder in args.folders:
        features(folder, net)
