"""Multimodal Transformer with persistent RGB-D memory and a spatial bypass."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from coforobo.policy.visual_student import GRID, KNOTS, MEMORY, Student

SCHEMAS = {'stereopatch':'scene-transformer-07', 'flat':'scene-transformer-07-flat',
           'first':'scene-transformer-07-first', 'direct':'scene-transformer-07-direct'}


def pack_patches(vision):
    """20 cells × (3 RGB + 3 depth + 1 geometry) tokens. No fitted transform."""
    rgbd,xyz,mask = vision.float().split([768,48,1],dim=-1)
    cells = torch.cat([rgbd,xyz*mask,mask],dim=-1)
    return F.pad(cells,(0,79)).reshape(len(cells),GRID.tokens*7,128)


class SpatialMLP(nn.Module):
    """Direct RGB-D projection: preserve all grid locations, no attention or pooling."""
    def __init__(self):
        super().__init__()
        # Match the parameter budget of the two-block StereoPatch encoder.
        self.layers = nn.Sequential(nn.Linear(817,77),nn.GELU(),nn.Flatten(1),
                                    nn.Linear(GRID.tokens*77,48),nn.LayerNorm(48))

    def forward(self,rgb,depth,xyz,mask):
        return self.layers(torch.cat([rgb,depth,xyz*mask,mask],dim=-1))


class SceneStudent(Student):
    """Persistent first *delivered* image plus eight recent observation pairs.

    No external policies, scene lookup, initial pose labels or progress input.
    The first-image projection is a single affine layer, fitted on train only.
    """
    spatial_mean: torch.Tensor
    spatial_weight: torch.Tensor
    posture_mean: torch.Tensor
    posture_std: torch.Tensor

    def __init__(self, *, flat=False, mode='stereopatch'):
        if mode not in SCHEMAS or (flat and mode!='stereopatch'):
            raise ValueError('Invalid scene input mode')
        super().__init__(channels=90)
        self.mode = 'flat' if flat else mode
        self.register_buffer('spatial_mean',torch.zeros(GRID.tokens*768))
        self.register_buffer('spatial_weight',torch.zeros(GRID.tokens*768,7))
        self.register_buffer('posture_mean',torch.zeros(7))
        self.register_buffer('posture_std',torch.ones(7))
        self.context = nn.Sequential(nn.Linear(7,64),nn.GELU(),nn.Linear(64,128))
        self.command = nn.Sequential(nn.Linear(45,128),nn.GELU(),nn.Linear(128,128))
        self.readout = nn.Linear(48,7)
        if self.mode=='flat':
            # Replace after initialization: identical shared weights and RNG stream.
            with torch.random.fork_rng(devices=[]):
                self.fusion = SpatialMLP()
        elif self.mode in ('first','direct'):
            # Preserve the shared initialization, but keep no fusion module or weights.
            del self.fusion
            if self.mode=='first':
                del self.readout
            else:
                # Fixed within-frame indices only. No temporal/execution index.
                pos = torch.arange(GRID.tokens*7)[:,None]*10000.**(-torch.arange(64)/64.)
                self.register_buffer('patch_pos',torch.cat([pos.sin(),pos.cos()],dim=1),persistent=False)

    patch_pos: torch.Tensor

    def _frame(self,vision,query):
        patches = pack_patches(vision)+self.patch_pos
        # First of the existing three layers attends directly to the patch values.
        sequence = torch.cat([patches,query[:,None]],dim=1)
        return self.temporal.layers[0](sequence)[:,-1]

    def tokens(self,vision,sensors):
        if self.mode not in ('first','direct'):
            return super().tokens(vision,sensors)
        motor = self.body(((sensors-self.mean)/self.std).clamp(-6,6))
        query = F.pad(motor,(48,0))
        if self.mode=='first':
            return query
        return self._frame(vision,query)

    def auxiliary(self,first,sensors):
        if self.mode=='first':
            return None
        if self.mode=='direct':
            # No sensor values in the vision-only auxiliary task.
            return self.readout(self._frame(first,sensors.new_zeros(len(first),128))[:,:48])
        return self.readout(self.tokens(first,sensors)[:,:48])

    def scene(self, first):
        x = first[:,:,:768].float().flatten(1)
        return ((x-self.spatial_mean) @ self.spatial_weight).clamp(-4.,4.)

    def decode(self, tokens, scene, previous):
        # The static scene token is common to all variants.
        z = tokens+self.position+self.command(previous)
        z = torch.cat([self.context(scene)[:,None],z],dim=1)
        if self.mode=='direct':
            for i in (1,2):
                z = self.temporal.layers[i](z)
        else:
            z = self.temporal(z)
        return self.head(z[:,-1]).reshape(-1,KNOTS,90)*self.scale

    def forward(self, vision, sensors, first=None):
        if first is None:
            raise ValueError('Missing first delivered RGB-D frame')
        z = self.tokens(vision.flatten(0,1),sensors.flatten(0,1))
        return self.decode(z.reshape(-1,MEMORY,128),self.scene(first),sensors[:,:,-45:])


def load_scene(path, device='cuda'):
    record = torch.load(path,weights_only=True,map_location='cpu')
    modes = {schema:mode for mode,schema in SCHEMAS.items()}
    if record['schema'] not in modes:
        raise ValueError('Not a scene Transformer')
    model = SceneStudent(mode=modes[record['schema']])
    model.load_state_dict(record['student'])
    return model.eval().to(device)
