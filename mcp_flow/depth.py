"""Rectified head-stereo depth for the MCP teacher (SGBM + left-right check)."""
from __future__ import annotations

import cv2
import numpy as np
from coforobo_h2.stereo import FOCAL, StereoPair

MAX_DISPARITY = 64


def estimate(pair: StereoPair) -> tuple[np.ndarray, np.ndarray]:
    """Return metric depth (m, NaN invalid) and a boolean validity mask."""
    if pair.rgb.shape != (2, 448, 544, 3) or pair.rgb.dtype != np.uint8:
        raise ValueError('Expected a rectified H2 stereo pair')
    gray = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in pair.rgb]
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=MAX_DISPARITY, blockSize=5,
                                    P1=8*3*5**2, P2=32*3*5**2, disp12MaxDiff=1,
                                    preFilterCap=63, uniquenessRatio=10, speckleWindowSize=100,
                                    speckleRange=32, mode=cv2.StereoSGBM_MODE_SGBM_3WAY)
    dl = matcher.compute(gray[0], gray[1]).astype('f') / 16.
    dr = matcher.compute(gray[1][:, ::-1].copy(), gray[0][:, ::-1].copy()).astype('f')[:, ::-1] / 16.
    w = dl.shape[1]
    xs = np.arange(w)[None, :] - np.rint(np.maximum(dl, 0)).astype(int)
    back = np.take_along_axis(dr, xs.clip(0, w - 1), axis=1)
    valid = (dl > 0) & (xs >= 0) & (np.abs(dl - back) <= 1.)
    baseline = float(np.linalg.norm(pair.origins[1] - pair.origins[0]))
    depth = np.where(valid, FOCAL * baseline / np.where(dl > 0, dl, 1.), np.nan).astype('f')
    return depth, valid


def stats(depth: np.ndarray, valid: np.ndarray) -> dict[str, object]:
    ok = valid & np.isfinite(depth)
    count = int(ok.sum())
    if not count:
        return dict(valid_fraction=0., median_m=None, p10_m=None, p90_m=None)
    values = depth[ok]
    return dict(valid_fraction=round(count / depth.size, 4),
                median_m=round(float(np.median(values)), 3),
                p10_m=round(float(np.percentile(values, 10)), 3),
                p90_m=round(float(np.percentile(values, 90)), 3))


def visualize(depth: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """RGB turbo colormap; invalid pixels black. Metric values are in depth/valid."""
    ok = valid & np.isfinite(depth)
    out = np.zeros((*depth.shape, 3), np.uint8)
    if not ok.any():
        return out
    lo, hi = np.percentile(depth[ok], [2, 98])
    if hi - lo < .05:
        hi = lo + .05
    norm = np.clip((depth - lo) / (hi - lo), 0., 1.)
    color = cv2.applyColorMap(np.rint(np.where(ok, norm, 0.) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    out[ok] = color[ok]
    return out
