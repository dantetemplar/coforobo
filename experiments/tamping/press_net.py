"""Causal local policy. No world reference, targets, displacement, sample index or clock."""
import numpy as np

from experiments.common.proprio import JOINTS

RIGHT = [i for i, name in enumerate(JOINTS) if name.startswith('right_') and i >= 15]
PERIOD = 5


class PressureHistory:
    def __init__(self):
        self.fast = self.slow = None

    def read(self, tau, touch):
        # 14 motor torques plus 3 taxel sums and their pressure centroids.
        pads = touch[1, :21].reshape(3, 7)
        loads = pads.sum(1)
        moments = pads @ np.array([3., 3., 2., 2., 0., 1., 1.])
        signal = np.concatenate((tau[RIGHT], loads, moments))
        if not np.isfinite(signal).all():
            raise ValueError('Nonfinite hand feedback')
        if self.fast is None:
            self.fast, self.slow = signal.copy(), signal.copy()
        self.fast += .07*(signal-self.fast)
        self.slow += .009*(signal-self.slow)
        return np.concatenate((self.fast, self.fast-self.slow))


class Release:
    def __init__(self, path):
        with np.load(path) as weights:
            self.mu, self.scale = weights['mu'], weights['scale']
            self.layers = [(weights[f'w{i}'], weights[f'b{i}']) for i in range(3)]
        self.history = PressureHistory()

    def observe(self, tau, touch):
        x = self.history.read(tau, touch)
        return self.logits(x)

    def logits(self, x):
        x = ((x-self.mu)/self.scale).clip(-5., 5.)
        for w, b in self.layers[:-1]:
            x = np.tanh(x @ w.T+b)
        w, b = self.layers[-1]
        return x @ w.T+b
