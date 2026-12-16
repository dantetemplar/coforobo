"""Training-only synthetic RGB-D. Never used by physical.capture or evaluation."""
from __future__ import annotations

import cv2
import numpy as np


def millimeters(z):
    out = np.zeros_like(z, dtype=np.uint16)
    valid = np.isfinite(z) & (z > 0)
    out[valid] = np.clip(np.rint(z[valid]*1000), 1, 65535).astype(np.uint16)
    return out


def visible_depth(mm, geometry, radius=1):
    """Approximate the stereo consistency mask by z-buffering the right eye.

    Forward-project left pixels into the matching grid (including the margin).
    At a collision the largest disparity is the nearest surface. Dilate the
    occluder by a small matching footprint, retaining continuous slopes.
    """
    h, w = mm.shape
    margin = geometry['margin']
    scale = geometry['focal_px'] * geometry['baseline_m'] * 1000
    disp = np.divide(scale, mm, where=mm>0, out=np.zeros_like(mm, dtype=np.float32))
    x = np.arange(margin, margin+w, dtype=np.int32)-np.rint(disp).astype(np.int32)
    valid = (mm>0) & (x>=0) & (disp<192)
    x = np.maximum(x, 0)
    y = np.arange(h, dtype=np.int32)[:, None]
    front = np.zeros((h, w+margin), dtype=np.float32)
    np.maximum.at(front, (y, x), np.where(valid, disp, 0))
    if radius:
        front = cv2.dilate(front, np.ones((2*radius+1, 2*radius+1), np.uint8))
    return np.where(valid & (front[y, x] <= disp+1.), mm, 0)


def visible_batch(mm, geometry, radius=1, *, device='cuda'):
    """Batched z-buffer on the same device as DeFM; call with short batches."""
    import torch
    from torch.nn import functional as F

    tensor = isinstance(mm, torch.Tensor)
    if radius < 0 or mm.ndim != 3 or mm.dtype != (torch.uint16 if tensor else np.uint16):
        raise ValueError('Expected uint16 [N,H,W] and non-negative radius')
    z = torch.as_tensor(mm, device=device, dtype=torch.float32)
    width = z.shape[-1]
    margin = geometry['margin']
    scale = geometry['focal_px'] * geometry['baseline_m'] * 1000
    # Direct division avoids reciprocal rounding across the one-pixel threshold.
    d = torch.full_like(z, scale).div_(z.clamp_min(1))
    x = torch.arange(margin, margin+width, device=device) - d.round().long()
    valid = (z > 0) & (x >= 0) & (d < 192)
    x.clamp_min_(0)
    front = z.new_zeros((*z.shape[:2], width+margin))
    front.scatter_reduce_(2, x, d.masked_fill(~valid, 0), 'amax')
    if radius:
        front = F.max_pool2d(front[:, None], 2*radius+1, stride=1, padding=radius)[:, 0]
    keep = valid & (front.gather(2, x) <= d+1.)
    result = z.masked_fill_(~keep, 0).to(torch.uint16)
    return result if tensor else result.cpu().numpy()


class SyntheticCamera:
    """No stereo network, right rendering, segmentation, Bayer noise or JPEG."""
    def __init__(self, eyes):
        self.eyes = eyes
        g = eyes.g
        self.geometry = g.describe()
        # Compose the two lens warps once, then antialias at 2x resolution.
        mx, my = g.mapx[:, 2*g.margin:], g.mapy[:, 2*g.margin:]
        self.maps = tuple(cv2.remap(a, mx, my, cv2.INTER_LINEAR) for a in (g.renderx, g.rendery))

    def frame(self, qpos, height, dose, tick, particles=None):
        g = self.eyes.g
        rgb, = self.eyes._render(qpos, height, dose, tick, 'left', particles)
        z, = self.eyes._render(qpos, height, dose, tick, 'depth', particles)
        dense = cv2.remap(rgb, *self.maps, cv2.INTER_LINEAR)
        left = cv2.resize(dense, (g.width, g.height), interpolation=cv2.INTER_AREA)
        # Same optical-frame correction as Eyes.truth, without rendering IDs.
        inside = (g.truthx>=0) & (g.truthx<g.rw) & (g.truthy>=0) & (g.truthy<g.rh)
        aligned = z[g.truthy.clip(0, g.rh-1), g.truthx.clip(0, g.rw-1)]*g.zscale
        return left, millimeters(np.where(inside, aligned, 0))
