"""Continuous stereo -> motor subspace BC. Only joint goals (not poses) label the images."""
import argparse
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import Dino, SHA256
from experiments.paired.paired_policy import tokens
from experiments.common.cell_teacher import save

DIM = 12


def pixels(rgb):
    # Fixed onboard workspace crop. Preserve fine edges within the patch even
    # where DINO's 14 pixel stride makes small translations ambiguous.
    x = rgb[:, :, 20:140, 44:164].astype('f')
    y = (x[..., 0]*.299+x[..., 1]*.587+x[..., 2]*.114)/255.
    return y.reshape(len(x), 2, 60, 2, 60, 2).mean((3, 5)).reshape(len(x), -1)


def basis(goals):
    x = goals[:, :, 17:24].astype(float)
    center = x.mean(axis=0)
    y = (x-center).reshape(len(x), -1)
    vals, axes = np.linalg.eigh(y @ y.T)
    codes = axes[:, :-DIM-1:-1]*np.sqrt(len(x))
    weights = (codes.T@y/len(x)).reshape(DIM, *center.shape)
    return center, weights, codes


def train(root, gpu):
    torch.set_num_threads(1)
    vision = Dino()
    if gpu:
        vision.accelerate(graph=False)
    files = sorted((root/'ik').glob('*.npz'))
    goals, features, appearance = [], [], []
    for file in files:
        with np.load(file) as data:
            y = data['goals']
            images = data['rgb'].reshape(-1, 2, 144, 176, 3)
        goals.append(y)
        appearance.append(pixels(images))
        features.append(np.concatenate([tokens(vision, images[i:i+12]) for i in range(0, len(images), 12)]))
        print(file, len(images), flush=True)
    n = sum(len(y) for y in goals[:-1])
    y = np.vstack(goals)
    center, weight, codes = basis(y[:n])
    archive = dict(center=center, components=weight, dino=SHA256)
    x = []
    for label, reps, gain in [('pixels', appearance, 1.), ('dino', features, .35)]:
        a = np.vstack(reps)
        average = a[:5*n].mean(0)
        f = a-average
        scale = np.sqrt(np.square(f[:5*n]).sum(1).mean())/gain
        archive[label+'_mean'] = average
        archive[label+'_scale'] = scale
        x.append(f/scale)
    x = np.hstack(x)
    train, val = x[:n*5], x[n*5:]
    gram = train@train.T
    target = np.repeat(codes, 5, axis=0)
    # Explicit linear readout in the frozen nonlinear features. Test examples
    # and exemplar keys are not retained in the deployed model.
    results = []
    for penalty in (.01, .001, .0001):
        w = (train.T@np.linalg.solve(gram.astype(float)+penalty*np.eye(len(gram)), target)).astype('f')
        pred = (val@w).reshape(-1, 5, DIM)
        estimate = center + np.einsum('nd,dtj->ntj', pred.mean(1), weight)
        err = estimate-y[n:, :, 17:24]
        results.append(dict(penalty=penalty, mean_mrad=float(abs(err).mean()*1000),
                            grasp_mrad=float(abs(err[:, 320:425]).mean()*1000)))
        print(results[-1], flush=True)
        if results[-1]['grasp_mrad'] == min(row['grasp_mrad'] for row in results):
            archive['projection'] = w
    with (root/'sight.npz').open('xb') as f:
        np.savez_compressed(f, **archive)
    with (root/'latent.npz').open('xb') as f:
        np.savez_compressed(f, codes=codes, predicted=(x@archive['projection']).reshape(-1, 5, DIM))
    save(root/'sight.json', dict(train=n, validation=len(y)-n, candidates=results))


class Sight:
    def __init__(self, path, *, gpu=False):
        with np.load(path) as src:
            if src['dino'].item() != SHA256:
                raise ValueError('Different stereo encoder')
            self.p = {k: src[k] for k in ('pixels_mean','pixels_scale','dino_mean','dino_scale','projection')}
        self.encoder = Dino()
        if gpu:
            self.encoder.accelerate(graph=False)

    def read(self, rgb):
        f = [(value-self.p[key+'_mean'])/self.p[key+'_scale'] for key, value in
             [('pixels', pixels(rgb[None])), ('dino', tokens(self.encoder, rgb[None]))]]
        return (np.hstack(f) @ self.p['projection'])[0]


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--gpu', action='store_true')
    a = p.parse_args()
    train(a.root, a.gpu)
