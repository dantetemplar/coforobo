"""Smooth spatial primitive. Only the release decision can come from the learned model."""
import numpy as np
from scipy.interpolate import CubicSpline


def travel(speed):
    if not 6 <= speed <= 18:
        raise ValueError('Invalid rate')
    step = speed/1000  # mm per physics sample
    n = int(15.65/step)+50
    return np.cumsum(step*np.minimum(1., np.arange(n)/100.))


class Stroke:
    def __init__(self, path, speed):
        if path.shape != (59, 67) or not np.isfinite(path).all():
            raise ValueError('Bad stroke geometry')
        self.step = speed/1000
        self.curve = CubicSpline(np.arange(len(path))*.28, path, axis=0)
        self.distance = travel(speed)
        self.down = self.curve(self.distance)

    def release(self, count):
        # Ramp to zero speed, then withdraw without a command discontinuity.
        v = self.step*min(1., (count-1)/100.)
        stop = self.distance[count-1]+np.cumsum(v*(1.-np.arange(1, 61)/60.))
        if stop[-1] > self.curve.x[-1]:
            raise ValueError('Out of stroke')
        brake = self.curve(stop)
        return brake, np.vstack([brake[::-1], self.down[:count][::-1]])
