"""One randomized reset pose for a normal demonstration."""


from __future__ import annotations

import numpy as np

from coforobo.config import CENTER, RANGE


def reset_scene(seed: int, *, vary_station: bool = False) -> np.ndarray:
    """Draw an unforced start pose inside the policy workspace, heel entirely on the mat."""
    rng = np.random.default_rng(seed)
    for _ in range(128):
        pose = CENTER+RANGE*rng.uniform(-1., 1., 3)
        yaw = np.deg2rad(pose[2])
        heel = pose[:2]-.175*np.array([np.cos(yaw), np.sin(yaw)])
        if np.all(abs(heel-[.39, 0.])+.012 <= [.17, .127]):
            station = rng.uniform(-.006, .006, 2) if vary_station else np.zeros(2)
            return np.r_[pose, station]
    raise ValueError('Unable to place portafilter on mat')
