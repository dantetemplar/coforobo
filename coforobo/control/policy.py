"""Small stateful residual policy for the 1 kHz H2 left wrist servo."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from coforobo.control.wrist_observer import CHECKPOINT, WristObserver
from coforobo.paths import OUT as _OUT

OUT = _OUT / 'contact_rl'
# Respect the largest displacement already tested for the early-relief study.
LOW = np.array([4., 2.5, 0., .8])
HIGH = np.array([8., 6., 2., 1.4])


@dataclass(frozen=True)
class Gains:
    onset: float
    span: float
    trend: float
    cap_mm: float

    def __post_init__(self) -> None:
        x = self.vector()
        if not ((LOW <= x) & (x <= HIGH)).all():
            raise ValueError('Unsafe or invalid wrist parameters')

    def vector(self) -> np.ndarray:
        return np.array([self.onset, self.span, self.trend, self.cap_mm])

    @classmethod
    def load(cls, path: Path | str) -> Gains:
        return cls(**json.loads(Path(path).read_text())['gains'])


REFERENCE = Gains(7., 4., 0., 1.)
EARLY = Gains(5.5, 4., 0., 1.4)


class WristPolicy(WristObserver):
    """Inputs are the desired and actual angles of seven finger joints.

    Construct once per rollout. A 40 ms EMA estimates rising compression.
    No contact sensor, fixture geometry, clock or task flags are available.
    """
    def __init__(self, gains: Gains) -> None:
        super().__init__(CHECKPOINT)
        self.gains = gains
        self.slow = 0.

    def fraction(self, target: np.ndarray, measured: np.ndarray) -> float:
        estimate = float(self.estimate(target, measured))
        if target[1] <= .125:
            self.slow = 0.
            return 0.
        rise = min(2., max(0., estimate - self.slow))
        self.slow += .025 * (estimate - self.slow)
        g = self.gains
        return float(np.clip((estimate + g.trend*rise - g.onset)/g.span, 0., 1.))
