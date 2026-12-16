"""Privileged simulator output, never a depth estimator or a robot sensor."""
import numpy as np


def depth_mm(z,far):
    # MuJoCo returns optical-axis metres, not Euclidean ray lengths. Discard
    # the background Z-buffer clear value rather than labelling it as a wall.
    valid = np.isfinite(z) & (z>0.) & (z<far*(1.-1.e-6))
    mm = np.rint(z[valid].astype(float)*1000.)
    depth = np.zeros(z.shape,np.uint16)
    depth[valid] = np.clip(mm,1,65535).astype(np.uint16)
    return depth
