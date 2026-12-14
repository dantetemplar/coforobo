"""Causal estimation of support load from robot-local sensors only.

The 20 ms reference force is a training label and evaluation metric only.
The residual augments (never replaces) the tactile/encoder wrist policy.
"""
import argparse
from pathlib import Path

import numpy as np

from experiments.common.policy import OUT
from experiments.feedback.touch import TouchPolicy

FOLDER = OUT / 'feedback'
WEIGHTS = FOLDER / 'fusion.npz'
GROUPS = {'arm': slice(0, 3), 'finger_tau': slice(3, 10), 'finger_dq': slice(10, 17),
          'pressure': slice(17, 20), 'inertial': slice(20, 32)}


def features(packet, wrench):
    # Scale by physical ranges rather than by tiny within-trajectory variances.
    digits = packet.touch[0, :21].reshape(3, 7).sum(1)
    imu = packet.imu[:, 4:].copy()
    imu[:, -1] -= 9.81
    imu /= [.1, .1, .1, 2., 2., 2.]
    return np.clip(np.concatenate((wrench[0, :3]/5., packet.tau[31:38]/.5, packet.dq[31:38]/.05,
                                   digits/10., imu.ravel())), -3., 3.)


class Memory:
    def __init__(self):
        self.fast = np.zeros(32)
        self.slow = np.zeros(32)

    def encode(self, sample):
        self.fast += .1*(sample-self.fast)
        self.slow += .01*(sample-self.slow)
        return np.concatenate((self.fast, self.fast-self.slow, [1.]))


class Fusion(TouchPolicy):
    def __init__(self, path=WEIGHTS, *, enabled=True):
        super().__init__(lambda: self.packet.touch)
        self.packet = None
        self.memory = Memory()
        self.enabled_fusion = enabled
        self.estimate_N = 0.
        self.extra_mm = 0.
        with np.load(path, allow_pickle=False) as data:
            self.fusion_weights = data['weights']
        if self.fusion_weights.shape != (65,) or not np.isfinite(self.fusion_weights).all():
            raise ValueError('Bad fusion checkpoint')

    def observe(self, packet, wrench):
        self.packet = packet
        encoded = self.memory.encode(features(packet, wrench))
        self.estimate_N = float(np.clip(encoded @ self.fusion_weights, 0., 20.))

    def fraction(self, target, measured):
        if self.packet is None:
            raise ValueError('Missing multimodal observation')
        base = super().fraction(target, measured)
        self.packet = None
        self.extra_mm = 0.
        if self.enabled_fusion and target[1] > .125 and self.filtered[0, :21].reshape(3, 7).sum(1).min() > .5:
            risk = np.clip((self.estimate_N-8.)/4., 0., 1.)
            self.extra_mm = float(.28*risk*(1.-base))
        return base + self.extra_mm/self.gains.cap_mm


def fit(paths, destination):
    inputs, loads = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            memory = Memory()
            x = np.stack([memory.encode(v) for v in data['features']])
            # Predict the next 20 ms of contact. The inputs at i stop at i.
            net = data['fork_vector']
            sums = np.vstack((np.zeros(3), np.cumsum(net, axis=0)))
            y = np.linalg.norm((sums[20:]-sums[:-20])/20, axis=1)
            if len(x) != len(net) or len(net) != 28200 or not np.isfinite(y).all():
                raise ValueError('Bad training episode')
            inputs.append(x[:len(y):5])
            loads.append(y[::5])
    x, y = np.vstack(inputs), np.concatenate(loads)
    importance = 1.+3.*(y > 8.)
    weighted = x.T*importance
    weights = np.linalg.solve(weighted@x + np.eye(x.shape[1])*10., weighted@y)
    with destination.open('xb') as f:
        np.savez(f, weights=weights, sources=[p.stem for p in paths], examples=len(y))
    print('Training windows:', len(y), 'in-sample MAE, N:', round(float(abs(x@weights-y).mean()), 3))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=FOLDER)
    args = p.parse_args()
    fit([args.folder/f'{name}.npz' for name in ('demo', 'control')], args.folder/'fusion.npz')
