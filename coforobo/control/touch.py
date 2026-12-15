"""Causal tactile feedback on top of the frozen early wrist regulator."""
from __future__ import annotations

from collections.abc import Callable, Mapping

import numpy as np

from coforobo.control.dex3 import MAX_N
from coforobo.control.policy import EARLY, WristPolicy


class TouchPolicy(WristPolicy):
    """Use pressure redistribution to act before the encoder estimate peaks.

    Exactly one call per 1 ms physics step. The callback provides only a
    previous (left, right) sample. No object names, contact positions, task
    state, or referee signals enter the controller.
    """
    def __init__(self, read: Callable[[], np.ndarray], enabled: bool = True) -> None:
        super().__init__(EARLY)
        self.read = read
        self.enabled = enabled
        self.filtered: np.ndarray = np.zeros((2, 33))
        self.rest: float = 0.
        self.samples: list[np.ndarray] = []
        self.trace: list[tuple[np.ndarray, np.ndarray]] = []
        self.requests: list[tuple[float, float]] = []

    def index_limit(self) -> float:
        return 6.

    def fraction(self, target: np.ndarray, measured: np.ndarray) -> float:
        cells = np.asarray(self.read(), dtype=float)
        if cells.shape != (2, 33) or not np.isfinite(cells).all() or cells.min() < 0 or cells.max() > MAX_N:
            raise ValueError('Expected two valid Dex3 pressure arrays in N')
        self.samples.append(cells.copy())
        self.trace.append((target.copy(), measured.copy()))
        self.filtered += .05*(cells-self.filtered)
        if self.enabled and self.filtered[1, 14:21].sum() > self.index_limit():
            raise RuntimeError('Excess tactile pressure on right index')
        thumb, middle, index = self.filtered[0, :21].reshape(3, 7).sum(axis=1)
        base = super().fraction(target, measured)
        # The fork pushes the handle into thumb and middle, unloading the
        # index. Use changes from the current grasp's slowly adapting balance,
        # not a fixed absolute grip strength. No action when not holding.
        balance = middle-index
        if min(thumb, middle, index) < .5 or target[1] <= .125:
            self.rest = balance
            extra = 0.
        else:
            self.rest += .002*(balance-self.rest)
            rising = np.clip((balance-self.rest-1.)/4., 0., 1.)
            # Require opposing compression to avoid responding to brief taps.
            extra = .25 * rising * np.clip((thumb-13.)/4., 0., 1.) * (1.-base)
        demand = float(base+extra if self.enabled else base)
        self.requests.append((base, demand))
        return demand

    def arrays(self) -> dict[str, np.ndarray | float]:
        target, measured = zip(*self.trace)
        return dict(target=np.array(target), measured=np.array(measured), cells_N=np.array(self.samples),
                    requests=np.array(self.requests), policy=EARLY.vector(), tactile=self.enabled)


def replay(data: Mapping[str, np.ndarray], relief_mm: np.ndarray) -> None:
    """Rebuild continuous wrist demand using only previous tactile samples and fingers."""
    samples = data['cells_N']
    if samples.shape != (len(relief_mm), 2, 33) or np.any(samples[0]):
        raise ValueError('Missing tactile frame or nonzero initial pressure')
    policy = TouchPolicy(iter(samples).__next__, bool(data['tactile']))
    state = 0.
    history = []
    for target, q in zip(data['target'], data['measured'], strict=True):
        demand = EARLY.cap_mm * policy.fraction(target, q)
        state += (.022 if demand > state else .009)*(demand-state)
        history.append(state)
    np.testing.assert_allclose(data['requests'], policy.requests, atol=1e-10, rtol=0.)
    np.testing.assert_allclose(history, relief_mm, atol=1e-8, rtol=0.)
