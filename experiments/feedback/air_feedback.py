"""Fast continuous hand policy. No privileged load, pulse, object pose or clock."""
import numpy as np

AXES = np.array([25, 26, 27, 28, 29, 30])
LIMITS = np.array([.012, .008, .012, .012, .012, .012])
FEATURES = 8


class Feedback:
    def __init__(self, weights, *, mode='fusion'):
        if mode not in ('fusion', 'touch', 'torque'):
            raise ValueError('Unknown reflex inputs')
        self.mode = mode
        self.weights = np.asarray(weights, float).reshape(len(AXES), FEATURES)
        self.pressure = None
        self.torque = None
        self.delta = np.zeros(len(AXES))
        self.trace = []

    def apply(self, command, touch, tau):
        p = touch[:21].reshape(3, 7).sum(1) if self.mode != 'torque' else np.zeros(3)
        torque = tau[[1, 3, 5]] if self.mode != 'touch' else np.zeros(3)
        if self.pressure is None:
            self.pressure = p.copy()
            self.torque = torque.copy()
        dp = (p-self.pressure)/5.
        dt = (torque-self.torque)/.35
        self.pressure += .04*(p-self.pressure)
        self.torque += .04*(torque-self.torque)
        # Smooth contact strength evolves with the measured pads, not an external latch.
        # In the torque-only airborne diagnostic remove the pad gate too.
        strength = 1. if self.mode == 'torque' else np.tanh(self.pressure/3.).prod()
        x = np.concatenate((dp, dt, [np.linalg.norm(dp), np.linalg.norm(dt)]))
        request = LIMITS*strength*np.tanh(self.weights @ x)
        self.delta += np.clip(.25*(request-self.delta), -.0015, .0015)
        self.trace.append(self.delta.copy())
        result = command.copy()
        result[AXES] += self.delta
        return result
