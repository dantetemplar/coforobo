"""Conditional movement primitive. Inference has no simulator or IK dependency."""
from itertools import combinations_with_replacement

import numpy as np
from scipy.interpolate import BSpline


def basis(x):
    """Third-order context features; all five coordinates from the stereo net."""
    x = np.asarray(x)
    terms = [np.ones(x.shape[:-1])]
    # Separate limb contexts keep the point/press independent of grasp yaw.
    for group, order in [(range(3), 4), (range(3, 5), 3)]:
        for degree in range(1, order + 1):
            for ids in combinations_with_replacement(group, degree):
                terms.append(x[..., ids].prod(-1))
    return np.stack(terms, axis=-1)


class MotorPolicy:
    """Bayesian phase tracking and conditional spline regression at 50 Hz.

    The internal coordinate is in demonstration milliseconds, not simulator
    time. Fuse a constant-rate prior with the measured encoder innovation.
    """
    period = 20

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.weights = archive['weights']
            self.knots = archive['knots']
            self.feedback = BSpline(self.knots, archive['feedback'], 3)
            self.noise = archive['noise']
            self.scan = float(archive['scan'])
            self.start = archive['start']
        self.progress = 0.
        self.seen = False
        self.rate_error = 0.
        self.transitions = []
        self._condition(np.zeros(5))

    def _condition(self, state):
        coeffs = np.tensordot(basis(state), self.weights, axes=1)
        self.motor = BSpline(self.knots, coeffs, 3)

    def retarget(self, state):
        """Blend a new context into the active movement, without resetting phase."""
        if not self.seen or not np.isfinite(state).all() or abs(state).max() > 1.12:
            raise ValueError('Invalid retargeting context')
        previous = self.motor
        self._condition(state)
        delta = BSpline(self.knots, previous.c - self.motor.c, 3)
        self.transitions.append((self.progress, delta))

    def reference(self, t, derivative=0):
        value = self.motor(t, derivative)
        # Smooth overlapping updates with a 600 ms cubic crossfade. Include
        # the derivative of the fade in the encoder innovation filter.
        for start, delta in self.transitions:
            u = np.clip((np.asarray(t) - start) / 600., 0, 1)[..., None]
            value += (1 - u*u*(3 - 2*u)) * delta(t, derivative)
            if derivative:
                value -= u*(1-u)*.01 * delta(t)
        return value

    @property
    def needs_image(self):
        return not self.seen and self.progress >= self.scan

    @property
    def finished(self):
        return self.progress >= self.knots[-1]

    def act(self, encoders, state=None):
        if self.needs_image:
            if state is None:
                raise ValueError('Missing visual observation')
            self._condition(state)
            self.seen = True
        elif state is not None:
            raise ValueError('Unexpected observation')
        if self.finished:
            raise ValueError('Episode ended')
        if encoders.shape != self.start.shape or not np.isfinite(encoders).all():
            raise ValueError('Invalid encoders')
        t = self.progress
        if self.transitions:
            self.transitions = [(s, d) for s, d in self.transitions if t-s < 600.]
        expected = self.reference(t) + self.feedback(t)
        error = encoders - expected
        # One-class policy: abstain on joint tracking faults, including a
        # blocked hand. No object contacts or oracle grasp flags are available.
        if np.max(abs(error) / self.noise) > 8:
            raise ValueError(f'Outside demonstrated encoder envelope at {t:.0f} ms')
        velocity = (self.reference(t, 1) + self.feedback(t, 1)) / self.noise
        correction = velocity @ (error / self.noise) / (1 / 2.**2 + velocity @ velocity)
        # Avoid accelerating the arms discontinuously at chunk boundaries.
        self.rate_error += .2 * (np.clip(correction, -1., 1.) - self.rate_error)
        advance = self.period + self.rate_error
        end = self.knots[-1] if self.seen else self.scan
        self.progress = min(t + advance, end)
        progress = np.linspace(t, self.progress, self.period, endpoint=False)
        return self.reference(progress), progress
