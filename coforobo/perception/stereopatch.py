"""Minimal StereoPatch RGB-D fusion (DINOv3 + DeFM, frozen encoders).

Implements the two asymmetric cross-attention blocks of StereoPatch
(arXiv:2609.15509): independent modality self-attention with 2-D grid
encoding, RGB queries attending to all depth keys/values with an
axis-decomposed learned 2-D relative-position bias, RGB-only updates, and a
small per-token FFN. The frozen encoders and their preprocessing live in
the probe driver; this module only contains trainable fusion + readout.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Grid:
    height: int
    width: int

    @property
    def tokens(self) -> int:
        return self.height * self.width


def _axis_embedding(positions: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    frequency = torch.exp(-torch.arange(half, device=positions.device, dtype=torch.float32)
                          * (math.log(10000.0) / max(half - 1, 1)))
    angle = positions.float()[:, None] * frequency[None, :]
    return torch.cat([angle.sin(), angle.cos()], dim=-1)


def grid_encoding(grid: Grid, dim: int, device: torch.device | None = None) -> torch.Tensor:
    """Fixed 2-D sinusoidal grid encoding [1, H*W, dim], row-major."""
    if dim % 4:
        raise ValueError('2-D grid encoding needs dim divisible by 4')
    ys = torch.arange(grid.height, device=device, dtype=torch.float32)
    xs = torch.arange(grid.width, device=device, dtype=torch.float32)
    if grid.height > 1:
        ys = ys / (grid.height - 1) * 2.0 - 1.0
    if grid.width > 1:
        xs = xs / (grid.width - 1) * 2.0 - 1.0
    row = _axis_embedding(ys, dim // 2)
    col = _axis_embedding(xs, dim // 2)
    table = row[:, None, :].expand(grid.height, grid.width, dim // 2)
    table = torch.cat([table, col[None, :, :].expand(grid.height, grid.width, dim // 2)], dim=-1)
    return table.reshape(1, grid.tokens, dim)


def sinusoid(xyz: torch.Tensor) -> torch.Tensor:
    """Patch 3-D position encoding (same 48-d form as the legacy probe)."""
    out = []
    for i in range(6):
        f = 2.0 ** i
        out.extend([torch.sin(xyz * f), torch.cos(xyz * f)])
    return torch.cat(out, -1)


class RelativeBias(nn.Module):
    """Block-specific, head-shared, axis-decomposed 2-D relative bias."""

    def __init__(self, grid: Grid) -> None:
        super().__init__()
        self.grid = grid
        self.row = nn.Parameter(torch.zeros(2 * grid.height - 1))
        self.col = nn.Parameter(torch.zeros(2 * grid.width - 1))

    def forward(self, device: torch.device) -> torch.Tensor:
        h, w = self.grid.height, self.grid.width
        ys = torch.arange(h, device=device).repeat_interleave(w)
        xs = torch.arange(w, device=device).repeat(h)
        dy = ys[None, :] - ys[:, None] + (h - 1)
        dx = xs[None, :] - xs[:, None] + (w - 1)
        return self.row[dy] + self.col[dx]


class SelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm(x)).reshape(b, n, 3, self.heads, d // self.heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        z = z.transpose(1, 2).reshape(b, n, d)
        return x + self.proj(z)


class CrossAttention(nn.Module):
    """RGB queries attend to all depth tokens with a 2-D relative bias."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm_q = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor, pos: torch.Tensor,
                bias: torch.Tensor) -> torch.Tensor:
        b, n, d = rgb.shape
        q = self.q(self.norm_q(rgb + pos)).reshape(b, n, self.heads, d // self.heads).transpose(1, 2)
        kv = self.kv(depth + pos).reshape(b, n, 2, self.heads, d // self.heads)
        kv = kv.permute(2, 0, 3, 1, 4)
        z = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=bias.view(1, 1, n, n))
        z = z.transpose(1, 2).reshape(b, n, d)
        return rgb + self.proj(z)


class FusionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, grid: Grid) -> None:
        super().__init__()
        self.sa_rgb = SelfAttention(dim, heads)
        self.sa_depth = SelfAttention(dim, heads)
        self.cross = CrossAttention(dim, heads)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(),
                                 nn.Linear(dim * 2, dim))
        self.bias = RelativeBias(grid)

    def forward(self, rgb: torch.Tensor, depth: torch.Tensor,
                pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        rgb = self.sa_rgb(rgb + pos)
        depth = self.sa_depth(depth + pos)
        rgb = self.cross(rgb, depth, pos, self.bias(rgb.device))
        rgb = rgb + self.ffn(rgb)
        return rgb, depth


class ResamplerHead(nn.Module):
    """Trainable cross-attention resampler to K latents + 3-D regression."""

    def __init__(self, dim: int = 384, latents: int = 64, heads: int = 6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Parameter(torch.randn(1, latents, dim) * 0.02)
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 2), nn.GELU(),
                                 nn.Linear(dim * 2, dim))
        self.pool = nn.Linear(dim, 1)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, 3))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = self.norm(tokens)
        q = self.query.expand(len(tokens), -1, -1)
        out, _ = self.cross(q, tokens, tokens)
        out = out + self.ffn(out)
        weight = torch.softmax(self.pool(out), dim=1)
        return self.head((out * weight).sum(1))


class StereoPatch(nn.Module):
    def __init__(self, grid: Grid, dim: int = 384, heads: int = 8, blocks: int = 2,
                 latents: int = 64, depth: bool = True) -> None:
        super().__init__()
        self.grid = grid
        self.depth = depth
        self.proj_rgb = nn.Linear(384, dim)
        self.proj_depth = nn.Linear(384, dim) if depth else None
        self.register_buffer('pos2d', grid_encoding(grid, dim))
        self.pos3d = nn.Sequential(nn.Linear(48, dim), nn.GELU(), nn.Linear(dim, dim)) if depth else None
        self.blocks = nn.ModuleList([FusionBlock(dim, heads, grid) for _ in range(blocks)]) if depth else None
        self.head = ResamplerHead(dim, latents)

    def forward(self, rgb_tokens: torch.Tensor, depth_tokens: torch.Tensor | None = None,
                xyz_features: torch.Tensor | None = None,
                xyz_valid: torch.Tensor | None = None) -> torch.Tensor:
        rgb = self.proj_rgb(rgb_tokens)
        if self.depth:
            if depth_tokens is None or self.proj_depth is None or self.blocks is None:
                raise ValueError('Depth tokens are required')
            depth = self.proj_depth(depth_tokens)
            pos = self.pos2d.to(rgb.device)
            for block in self.blocks:
                rgb, depth = block(rgb, depth, pos)
            if self.pos3d is not None and xyz_features is not None and xyz_valid is not None:
                rgb = rgb + self.pos3d(xyz_features) * xyz_valid
        return self.head(rgb)
