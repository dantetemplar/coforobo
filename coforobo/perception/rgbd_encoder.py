"""Stage 1 RGB-D visual encoder and probes (frozen DINOv2 + learned depth fuse).

Input: rectified left-eye RGB-D frame from stereo_rgbd (608x448): RGB, metric
depth from a frozen stereo matcher, validity mask. Encoder:
  frozen DINOv2 ViT-S/14 patch tokens on RGB (input resized to 336x448)
  + learned embedding of depth and mask per patch
  + learned MLP on the 3D position of each patch (depth + intrinsics; camera
    frame, fixed head-to-torso transform in the native scene)
  -> 64 learned cross-attention latents.
Probes predict the portafilter position in the rectified camera frame from
the latents; simulator labels are supervision only. RGB-only is an ablation.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from coforobo.perception.dino_encoder import WEIGHTS

FOCAL = 380.54876757037914
CX = 387.3888473175917
CY = 223.5
MARGIN = 128
WIDTH, HEIGHT = 608, 448
DINO_H, DINO_W = 336, 448
LATENTS = 64


class DinoPatches(nn.Module):
    """Frozen DINOv2 ViT-S/14 for arbitrary 14-pixel grids; returns patch tokens."""
    def __init__(self) -> None:
        super().__init__()
        p = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
        self.register_buffer('grid', p['pos_embed'][:, 1:])
        self.pw = nn.Parameter(p['patch_embed.proj.weight'], requires_grad=False)
        self.pb = nn.Parameter(p['patch_embed.proj.bias'], requires_grad=False)
        self.nw = nn.Parameter(p['norm.weight'], requires_grad=False)
        self.nb = nn.Parameter(p['norm.bias'], requires_grad=False)
        self.blocks = nn.ModuleList()
        keys = ('norm1.weight', 'norm1.bias', 'norm2.weight', 'norm2.bias', 'attn.qkv.weight',
                'attn.qkv.bias', 'attn.proj.weight', 'attn.proj.bias', 'ls1.gamma', 'ls2.gamma',
                'mlp.fc1.weight', 'mlp.fc1.bias', 'mlp.fc2.weight', 'mlp.fc2.bias')
        self.names = ('n1w', 'n1b', 'n2w', 'n2b', 'qkvw', 'qkvb', 'projw', 'projb', 'l1', 'l2',
                      'f1w', 'f1b', 'f2w', 'f2b')
        for i in range(12):
            pre = f'blocks.{i}.'
            self.blocks.append(nn.ParameterDict({
                name: nn.Parameter(p[pre+key], requires_grad=False)
                for name, key in zip(self.names, keys, strict=True)}))

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        # already normalised CHW float, 14-pixel grid compatibility checked by caller
        x = F.conv2d(rgb, self.pw, self.pb, stride=14)
        b, d, h, w = x.shape
        n = h*w
        x = x.flatten(2).transpose(1, 2)
        grid = self.grid
        if not isinstance(grid, torch.Tensor):
            raise TypeError("Grid buffer must be a tensor")
        pos0 = torch.reshape(grid, (1, 37, 37, d))
        pos = torch.permute(pos0, (0, 3, 1, 2))
        pos = F.interpolate(pos, size=(h, w), mode='bicubic', align_corners=False)
        x = x+pos.flatten(2).transpose(1, 2)
        for item in cast(Iterable[nn.ParameterDict], self.blocks):
            blk = item
            def norm(a: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
                return F.layer_norm(a, (d,), w, b, 1e-6)
            qkv = F.linear(norm(x, blk['n1w'], blk['n1b']), blk['qkvw'], blk['qkvb']).view(b, n, 3, 6, 64)
            q, k, v = torch.unbind(torch.permute(qkv, (2, 0, 3, 1, 4)), 0)
            z = F.scaled_dot_product_attention(q, k, v)
            x = x+blk['l1']*F.linear(z.transpose(1, 2).reshape(b, n, d), blk['projw'], blk['projb'])
            z = F.gelu(F.linear(norm(x, blk['n2w'], blk['n2b']), blk['f1w'], blk['f1b']))
            x = x+blk['l2']*F.linear(z, blk['f2w'], blk['f2b'])
        x = F.layer_norm(x, (d,), self.nw, self.nb, 1e-6)
        return x.reshape(b, h, w, d)


def sinusoid(xyz: torch.Tensor, d: int = 384) -> torch.Tensor:
    out = []
    for i in range(6):
        f = 2.**i
        out.extend([torch.sin(xyz*f), torch.cos(xyz*f)])
    return torch.cat(out, -1)


class Encoder(nn.Module):
    def __init__(self, depth: bool = True, latents: int = LATENTS, dense: bool = False,
                 full: bool = False) -> None:
        super().__init__()
        self.depth = depth
        self.dense = dense
        self.full = full
        self.dino = DinoPatches()
        self.depth_embed = nn.Linear(4, 384) if depth else None
        self.pos_embed = nn.Sequential(nn.Linear(48, 384), nn.GELU(), nn.Linear(384, 384)) if depth else None
        self.norm = nn.LayerNorm(384)
        self.query = nn.Parameter(torch.randn(1, latents, 384)*.02)
        self.cross = nn.MultiheadAttention(384, 6, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 768), nn.GELU(), nn.Linear(768, 384))
        self.pool = nn.Linear(384, 1)
        self.head = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 128), nn.GELU(), nn.Linear(128, 3))
        self.proj = nn.Conv2d(384, 32, 1) if dense else None
        self.dec = None
        if dense:
            self.dec = nn.Sequential(nn.Conv2d(37, 64, 3, padding=1), nn.SiLU(), nn.Conv2d(64, 64, 3, padding=1),
                                     nn.SiLU(), nn.Conv2d(64, 1, 1))

    def tokens(self, rgb: torch.Tensor) -> torch.Tensor:
        img = rgb.float()/255.
        img = (img-torch.tensor([.485, .456, .406], device=img.device))/torch.tensor(
            [.229, .224, .225], device=img.device)
        img = img.permute(0, 3, 1, 2)
        size = (448, 616) if self.full else (DINO_H, DINO_W)
        img = F.interpolate(img, size=size, mode='bilinear', align_corners=False)
        return self.dino(img)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, mask: torch.Tensor,
                tokens: torch.Tensor | None = None) -> torch.Tensor:
        # rgb uint8 [B, 448, 608, 3] (cropped left output); depth/mask [B,608,448]
        b = len(rgb)
        tok = self.tokens(rgb) if tokens is None else tokens
        gh, gw = tok.shape[1], tok.shape[2]
        if self.depth:
            d = depth.float()
            m = mask.float()
            d = torch.where(m > 0, d, torch.zeros_like(d))
            if self.dense:
                dz = F.interpolate(d[:, None]*m[:, None], size=(112, 154), mode='area')[:, 0]
                mz = F.interpolate(m[:, None], size=(112, 154), mode='area')[:, 0]
                zd = dz/mz.clamp_min(1e-6)
                vd = (mz > .5).float()
                assert self.proj is not None and self.dec is not None
                f = self.proj(tok.permute(0, 3, 1, 2))
                f = F.interpolate(f, size=(112, 154), mode='bilinear', align_corners=False)
                pix = F.interpolate(rgb.permute(0, 3, 1, 2).float()/255., size=(112, 154), mode='area')
                feats0 = torch.cat([f, pix, ((torch.log(zd.clamp_min(.2))-.0)*vd)[:, None], vd[:, None]], 1)
                logits = self.dec(feats0)[:, 0].flatten(1)
                logits = logits.masked_fill(vd.flatten(1) <= 0, -1e9)
                self.last_logits = logits.view(b, 112, 154)
                w = torch.softmax(logits, dim=1)
                xs = (torch.arange(154, device=w.device)+.5)*WIDTH/154
                ys = (torch.arange(112, device=w.device)+.5)*HEIGHT/112
                yy, xx = torch.meshgrid(ys, xs, indexing='ij')
                x3 = (xx-CX)/FOCAL*zd
                y3 = (yy-CY)/FOCAL*zd
                centers = torch.stack([x3.flatten(1), y3.flatten(1), zd.flatten(1)], -1)
                return (w[:, :, None]*centers).sum(1)
            # Pool depth/mask to patch grid (area average of valid depth).
            d4 = d[:, None]
            m4 = m[:, None]
            num = F.interpolate(d4*m4, size=(gh, gw), mode='area')[:, 0]
            den = F.interpolate(m4, size=(gh, gw), mode='area')[:, 0].clamp_min(1e-6)
            dm = num/den
            var = F.interpolate(d4*d4*m4, size=(gh, gw), mode='area')[:, 0]/den-dm*dm
            msmall = (den > .05).float()
            feats = torch.stack([torch.log(dm.clamp_min(.05))*msmall, msmall,
                                 torch.sqrt(var.clamp_min(0))*msmall, den], -1)
            assert self.depth_embed is not None and self.pos_embed is not None
            tok = tok+self.depth_embed(feats)
            # patch centre positions in camera frame
            xs = (torch.arange(gw, device=dm.device)+.5)*WIDTH/gw
            ys = (torch.arange(gh, device=dm.device)+.5)*HEIGHT/gh
            yy, xx = torch.meshgrid(ys, xs, indexing='ij')
            z = dm
            z = torch.where(msmall > 0, z, torch.zeros_like(z))
            x = (xx-CX)/FOCAL*z
            y = (yy-CY)/FOCAL*z
            xyz = torch.stack([x/2., y/2., z/2., z/2.], -1)  # scale to ~unit
            tok = tok+self.pos_embed(sinusoid(xyz))
        tok = self.norm(tok)
        flat = tok.flatten(1, 2)
        q = self.query.expand(b, -1, -1)
        out, _ = self.cross(q, flat, flat)
        out = out+self.ffn(out)
        w = torch.softmax(self.pool(out), dim=1)
        return self.head((out*w).sum(1))


def load_batch(folder: Path, depth_file: str, indexes: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with np.load(folder/'frames.npz') as f:
        left = f['left'][indexes][:, :, MARGIN:, :]
        tool = f['tool'][indexes]
    with np.load(folder/depth_file) as f:
        disp = f['disparity'][indexes]
    depth = np.where(disp > 0, FOCAL*.060/np.where(disp > 0, disp, 1.), 0.).astype('f')
    mask = (disp > 0).astype('f')
    rgb = left.astype(np.uint8)
    return torch.from_numpy(np.ascontiguousarray(rgb)), torch.from_numpy(depth), torch.from_numpy(mask), \
        torch.from_numpy(tool.astype('f'))
