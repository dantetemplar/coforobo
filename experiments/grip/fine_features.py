"""Preserve all 66 normal-load taxels, in addition to the finger totals."""
import numpy as np
import torch
from torch import nn

from experiments.common.compress_net import PressAdjustment, channels


def fine(q,tau,touch):
    groups = channels(q,tau,touch)
    cells = touch.reshape(*touch.shape[:-2],66)
    return np.concatenate([groups,cells],axis=-1)


class FinePress(PressAdjustment):
    def __init__(self):
        super().__init__()
        size = 22+2*(63+66)
        self.mean = torch.zeros(size)
        self.scale = torch.ones(size)
        self.net = nn.Sequential(nn.Linear(size,192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,14))
