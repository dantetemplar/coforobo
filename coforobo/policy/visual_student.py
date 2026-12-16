"""Causal RGB-D chunk policy. No privileged state or absolute episode clock."""
from __future__ import annotations

import torch
from torch import nn

from coforobo.perception.stereopatch import Grid, StereoPatch

MEMORY = 8
KNOTS = 15
JOINTS = [14, *range(17,45)]
GRID = Grid(4,5)


class Student(nn.Module):
    mean: torch.Tensor
    std: torch.Tensor
    scale: torch.Tensor
    fusion: nn.Module

    def __init__(self, *, channels: int = len(JOINTS)):
        super().__init__()
        self.channels = channels
        self.register_buffer('mean', torch.zeros(2255))
        self.register_buffer('std', torch.ones(2255))
        self.register_buffer('scale', torch.ones(KNOTS,channels))
        self.fusion = StereoPatch(GRID, dim=48, heads=4, latents=4)
        self.fusion.head.head = nn.Sequential()
        self.body = nn.Sequential(nn.Linear(2255,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,80))
        self.position = nn.Parameter(torch.randn(MEMORY,128)*.02)
        self.temporal = nn.TransformerEncoder(nn.TransformerEncoderLayer(
            128,4,384,.05,activation='gelu',batch_first=True,norm_first=True),3,enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.GELU(),nn.Linear(256,channels*KNOTS))

    def tokens(self, vision, sensors):
        rgb, dep, xyz, mask = vision.float().split([384,384,48,1], dim=-1)
        fused = self.fusion(rgb, dep, xyz, mask)
        proprio = self.body(((sensors-self.mean)/self.std).clamp(-6,6))
        return torch.cat([fused,proprio],dim=-1)

    def predict(self, history):
        # Only the last token is decoded. All eight tokens precede the target.
        z = self.temporal(history+self.position)[:, -1]
        return self.head(z).reshape(-1,KNOTS,self.channels)*self.scale

    def forward(self, vision, sensors):
        z = self.tokens(vision.flatten(0,1),sensors.flatten(0,1))
        return self.predict(z.reshape(-1,MEMORY,128))
