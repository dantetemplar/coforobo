"""Experimental wrist preload while the opposite index operates a switch."""
from __future__ import annotations

import numpy as np

from coforobo.control.proprio import JOINTS, Packet


class SeatSupport:
    """Consume only latched robot observations and nominal arm commands at 1 kHz.

    Support pushes the handle into the middle finger and unloads the index.
    If that balance reverses while the arm is holding, lower the commanded
    wrist slightly. No contact IDs, tool poses, dose or replay clock are inputs.
    """
    index_joint = JOINTS.index('right_hand_index_0_joint')

    def __init__(self, limit_mm: float, balance_n: float = 6., *, slow_release: bool = True):
        self.slow_release = slow_release
        if not 4. <= balance_n <= 6.:
            raise ValueError('Expected tactile balance setpoint in [4, 6] N')
        self.balance_n = balance_n
        if not 0 < limit_mm <= .6:
            raise ValueError('Expected wrist preload bound in (0, 0.6] mm')
        self.limit = limit_mm * .001
        self.filtered = np.zeros((2,3))
        self.hold: np.ndarray | None = None
        self.pressed = 0
        self.offset = 0.
        self.peak = 0.

    def update(self, packet: Packet, arm: np.ndarray) -> float:
        loads = packet.touch[:,:21].reshape(2,3,7).sum(2)
        if not np.isfinite(loads).all() or (loads < 0.).any():
            raise ValueError('Invalid fingertip load')
        self.filtered += .05*(loads-self.filtered)
        left,right = self.filtered[0],self.filtered[1]
        gripping = left.min() > 1.
        pointing = packet.q[self.index_joint] < .3 and right[:2].max() < .25
        self.pressed = self.pressed+1 if gripping and pointing and right[2]>.4 else 0
        if self.pressed == 30:
            self.hold = arm.copy()
        if self.hold is not None and (not gripping or not pointing or abs(arm-self.hold).max()>.001):
            self.hold = None
        demand = 0.
        if self.hold is not None:
            balance = left[1]-left[2]
            # Start before the index is fully loaded: tactile filtering and
            # wrist motion both introduce delay when the other arm retreats.
            demand = self.limit * np.clip((self.balance_n-balance)/2.,0.,1.)
        # Support must not vanish when the right arm swings back: filter
        # unloading over ~0.5 s, but release normally once the hold ends.
        gain = .002 if self.slow_release and self.hold is not None and demand < self.offset else .012
        self.offset += float(np.clip(gain*(demand-self.offset),-4e-6,4e-6))
        self.peak = max(self.peak,self.offset)
        return self.offset
