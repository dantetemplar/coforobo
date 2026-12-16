"""Tensor implementation of the h2-rgbd-1 sensor, independent of the GL context.

The random law matches the NumPy reference, not its particular random sequence.
A frame owns its generator, so worker scheduling cannot change the noise seed.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.perception import fisheye as fe


class TensorSensor:
    def __init__(self, g, device='cuda'):
        self.device = torch.device(device)
        self.lut = torch.as_tensor(fe._LUT, device=device)
        h, w = g.renderx.shape
        # OpenCV INTER_LINEAR rounds map coordinates to a 1/32 pixel grid.
        # Gather only the RGGB channel visible at each photosite, not full RGB.
        x, y = (np.rint(a*32).astype(np.int32) for a in (g.renderx, g.rendery))
        if x.min() < 0 or y.min() < 0 or x.max() >= (g.rw-1)*32 or y.max() >= (g.rh-1)*32:
            raise ValueError('Sensor window exceeds the raw render')
        channel = (np.arange(h, dtype=np.int32)[:, None] % 2 + np.arange(w, dtype=np.int32) % 2)
        index = ((y//32)*g.rw+x//32)*3 + channel
        self.indices = torch.as_tensor(np.stack([index+k for k in (0, 3, 3*g.rw, 3*g.rw+3)]),
                                       device=device, dtype=torch.long)
        u, v = x%32, y%32
        weights = np.stack([(32-u)*(32-v), u*(32-v), (32-u)*v, u*v])
        self.weights = torch.as_tensor(weights, device=device, dtype=torch.float32)
        self.channel = torch.as_tensor(channel, device=device, dtype=torch.long)[None, None]
        # Bilinear Bayer interpolation: tent for R/B; cross for green.
        rb = [[1, 2, 1], [2, 4, 2], [1, 2, 1]]
        green = [[0, 1, 0], [1, 4, 1], [0, 1, 0]]
        self.kernel = torch.tensor([rb, green, rb], device=device, dtype=torch.float32)[:, None]/4
        grid = np.stack([np.rint(g.mapx*32)/(16*(w-1))-1, np.rint(g.mapy*32)/(16*(h-1))-1], -1)
        self.grid = torch.as_tensor(grid, device=device)[None]

    def mosaic(self, images):
        values = images.flatten(1)[:, self.indices]
        raw = ((values*self.weights).sum(1)+512).floor_divide_(1024).long()
        return self.lut[raw]

    def expose(self, raw, analog, generator):
        if not fe.GAIN[0] <= analog <= fe.GAIN[1]:
            raise ValueError('Invalid analog gain')
        e = torch.poisson(raw*(fe.WHITE/analog), generator=generator).clamp_max_(fe.FULL_WELL)
        e.add_(torch.randn(e.shape, generator=generator, device=e.device), alpha=fe.READ)
        return e.mul_(analog).mul_(4095).div_(fe.FULL_WELL).round_().clamp_(0, 4095)

    def demosaic(self, dn):
        n, h, w = dn.shape
        rgb = dn.new_zeros((n, 3, h, w))
        rgb.scatter_(1, self.channel.expand(n, -1, -1, -1), dn[:, None])
        rgb = F.conv2d(rgb, self.kernel, groups=3)
        # OpenCV copies the first/last interpolated row and column at the edges.
        rgb = F.pad(rgb.add_(.5).floor_(), (1, 1, 1, 1), mode='replicate')
        return rgb.mul_(fe.FULL_WELL/(4095*fe.WHITE))

    def rectify(self, rgb):
        dense = F.grid_sample(rgb, self.grid.expand(len(rgb), -1, -1, -1), align_corners=True)
        small = F.avg_pool2d(dense, 2).clamp_(0, 1)
        srgb = torch.where(small <= .0031308, small*12.92, small.pow(1/2.4)*1.055-.055)
        return srgb.mul_(255).round_().byte().permute(0, 2, 3, 1).contiguous()

    @torch.inference_mode()
    def pair(self, radiance, analog, rng):
        images = radiance if isinstance(radiance,torch.Tensor) else torch.from_numpy(np.stack(radiance))
        images = images.to(self.device)
        generator = torch.Generator(device=self.device).manual_seed(int(rng.integers(2**63)))
        dn = self.expose(self.mosaic(images), analog, generator)
        return self.rectify(self.demosaic(dn)).cpu().numpy()
