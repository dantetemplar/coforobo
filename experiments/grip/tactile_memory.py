"""Causal lagged load patches for the continuous arm readout (1 kHz packets)."""
import numpy as np
import torch
from torch import nn

from experiments.common.compress_net import PressAdjustment
from experiments.grip.fine_features import fine

LAGS = (300,800,1400,2400)
WINDOW = 50
CELLS = 66
WIDTH = CELLS*len(LAGS)


def memory_features(q,tau,touch):
    """Ordinary fast and slow features. History is appended after both filters."""
    return fine(q,tau,touch)


def offline(touch):
    """Output i uses the packets preceding i, never the command's own response."""
    values = np.asarray(touch,dtype=float).reshape(len(touch),CELLS)
    buf = np.pad(values,((max(LAGS)+WINDOW,0),(0,0)),mode='edge')
    total = np.vstack([np.zeros((1,CELLS)),np.cumsum(buf,axis=0)])
    history = []
    for age in LAGS:
        start = max(LAGS)-age
        end = start+len(values)
        history.append((total[start+WINDOW:end+WINDOW]-total[start:end])/WINDOW)
    return np.column_stack(history)


class TactileBuffer:
    def __init__(self):
        self.values = None
        self.offset = 0
        self.back = np.asarray(LAGS)[:,None]+np.arange(1,WINDOW+1)

    def append(self,touch):
        item = np.asarray(touch,dtype=float).reshape(CELLS)
        if self.values is None:
            self.values = np.tile(item,(max(LAGS)+WINDOW,1))
        self.values[self.offset] = item
        self.offset = (self.offset+1)%len(self.values)

    def features(self):
        if self.values is None:
            raise ValueError('Missing prior skin packet')
        indices = (self.offset-self.back)%len(self.values)
        return self.values[indices].mean(axis=1).ravel()

    def restore(self,values,offset):
        if values.shape!=(max(LAGS)+WINDOW,CELLS) or not 0<=offset<len(values):
            raise ValueError('Incompatible tactile buffer')
        self.values = values.copy()
        self.offset = int(offset)


class MemoryPress(PressAdjustment):
    def __init__(self):
        super().__init__()
        size = 280+WIDTH
        self.mean = torch.zeros(size)
        self.scale = torch.ones(size)
        self.net = nn.Sequential(nn.Linear(size,192),nn.SiLU(),nn.Linear(192,96),nn.SiLU(),nn.Linear(96,14))
