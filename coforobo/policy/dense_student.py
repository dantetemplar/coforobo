"""RGB, depth, proprioception, touch and commands as distinct Transformer tokens."""
from __future__ import annotations

import torch
from torch import nn

from coforobo.perception.stereopatch import Grid, grid_encoding
from coforobo.policy.consolidation import (
    ARCHIVE,
    IMAGE_COUNTS,
    SLOTS,
    archive_grid,
    collect,
    current_grid,
    history_weights,
    recent_grid,
)
from coforobo.policy.kv_cache import ArchiveStream, DenseStream
from coforobo.policy.visual_student import KNOTS, MEMORY

GRID = Grid(12,16)
WIDTH = 128
SCHEMA = 'dense-multimodal-08'
STREAM_SCHEMA = 'dense-stream-09'
ARCHIVE_SCHEMA = 'dense-archive-10'


def motor_encoder(size: int):
    return nn.Sequential(nn.Linear(size,WIDTH),nn.LayerNorm(WIDTH),nn.GELU(),nn.Linear(WIDTH,WIDTH))


class DenseStudent(nn.Module):
    """All 3072 image tokens remain addressable at each of three decoder layers.

    Action queries are learned output slots, never demonstrated actions. Positions
    are relative to the observation window, not absolute simulator time.
    """
    static_memory = False
    mean: torch.Tensor
    std: torch.Tensor
    scale: torch.Tensor
    grid: torch.Tensor

    def __init__(self):
        super().__init__()
        self.register_buffer('mean',torch.zeros(2255))
        self.register_buffer('std',torch.ones(2255))
        self.register_buffer('scale',torch.ones(KNOTS,90))
        self.register_buffer('grid',grid_encoding(GRID,WIDTH),persistent=False)
        self.rgb = nn.Linear(384,WIDTH)
        self.depth = nn.Linear(384+48+1,WIDTH)
        self.proprio = motor_encoder(10*155)
        self.tactile = motor_encoder(10*33)
        self.previous = motor_encoder(45)
        self.modality = nn.Parameter(torch.randn(6,WIDTH)*.1)
        self.lag = nn.Parameter(torch.randn(1,MEMORY,1,WIDTH)*.1)
        self.queries = nn.Parameter(torch.randn(1,KNOTS,WIDTH)*.1)
        self.image_norm = nn.LayerNorm(WIDTH)
        layer = nn.TransformerDecoderLayer(WIDTH,4,384,.05,activation='gelu',batch_first=True,norm_first=True)
        self.decoder = nn.TransformerDecoder(layer,3,norm=nn.LayerNorm(WIDTH))
        self.head = nn.Sequential(nn.Linear(WIDTH,256),nn.GELU(),nn.Linear(256,90))

    def stream(self) -> DenseStream:
        return DenseStream(self)

    def image_tokens(self,vision):
        if vision.ndim!=3 or vision.shape[1:]!=(GRID.tokens,817):
            raise ValueError('Expected native 12x16 DINOv3/DeFM grids')
        rgb,depth,xyz,mask = vision.float().split([384,384,48,1],dim=-1)
        r = self.rgb(rgb)+self.modality[0]+self.grid
        d = self.depth(torch.cat([depth,xyz*mask,mask],dim=-1))+self.modality[1]+self.grid
        return self.image_norm(torch.cat([r,d],dim=1))

    def motor_tokens(self,sensors):
        if sensors.ndim!=2 or sensors.shape[1]!=2255:
            raise ValueError('Expected ten motor packets followed by the last command')
        x = ((sensors-self.mean)/self.std).clamp(-6.,6.)
        packets = x[:,:-45].reshape(-1,10,221)
        # q/dq/tau and two IMUs in SDK order, then two 33-taxel arrays.
        proprio,left,right = packets.split([155,33,33],dim=-1)
        return torch.stack([self.proprio(proprio.flatten(1)),self.tactile(left.flatten(1)),
                            self.tactile(right.flatten(1)),self.previous(x[:,-45:])],dim=1)+self.modality[2:]

    def decode(self,images,motors):
        if (images.shape[1:]!=(MEMORY,384,WIDTH) or motors.shape[1:]!=(MEMORY,4,WIDTH)
                or len(images)!=len(motors)):
            raise ValueError('Expected eight complete multimodal observations')
        memory = (images+self.lag).flatten(1,2)
        queries = self.queries.expand(len(motors),-1,-1)
        output = self.decode_queries(queries,motors,memory)
        return self.head(output)*self.scale

    def decode_queries(self,queries,motors,memory):
        body = (motors+self.lag).flatten(1,2)
        output = self.decoder(torch.cat([body,queries],dim=1),memory)
        return output[:,-KNOTS:]

    def forward(self,vision,sensors):
        if vision.ndim!=4 or sensors.ndim!=3 or vision.shape[:2]!=sensors.shape[:2] or vision.shape[1]!=MEMORY:
            raise ValueError('Expected matching eight-frame histories')
        images = self.image_tokens(vision.flatten(0,1)).unflatten(0,(len(vision),MEMORY))
        motors = self.motor_tokens(sensors.flatten(0,1)).unflatten(0,(len(sensors),MEMORY))
        return self.decode(images,motors)


class StreamingStudent(DenseStudent):
    """Version 09: only action queries update; all observation tokens are read-only.

    This is the differentiable, full-window training/reference path. Lag is
    added *after* motor normalization so projected content is age-independent.
    No output slot or hidden state can carry information beyond the window.
    """
    static_memory = True

    def decode_queries(self,queries,motors,memory,weights=None):
        x = queries
        for layer in self.decoder.layers:
            q = layer.norm1(x)
            normalized = layer.norm1(motors)
            if weights is not None:
                past = collect(weights,normalized)
                normalized = torch.cat([past,normalized.flatten(0,1)[:,None]],dim=1)
            body = (normalized+self.lag).flatten(1,2)
            kv = torch.cat([body,q],dim=1)
            x = x+layer.dropout1(layer.self_attn(q,kv,kv,need_weights=False)[0])
            x = x+layer.dropout2(layer.multihead_attn(layer.norm2(x),memory,memory,need_weights=False)[0])
            h = layer.dropout(layer.activation(layer.linear1(layer.norm3(x))))
            x = x+layer.dropout3(layer.linear2(h))
        assert self.decoder.norm is not None
        return self.decoder.norm(x)


class ArchiveStudent(StreamingStudent):
    """Equal visual and robot context budgets with ordered, bounded consolidation."""
    slot_index: torch.Tensor

    def __init__(self):
        super().__init__()
        self.lag = nn.Parameter(torch.randn(1,SLOTS,1,WIDTH)*.1)
        # q, dq, tau, two IMUs, two tactile arrays, last action.
        self.proprio = nn.ModuleList([motor_encoder(10*size) for size in (45,45,45,10,10)])
        self.modality = nn.Parameter(torch.randn(10,WIDTH)*.1)
        index = torch.arange(SLOTS).repeat_interleave(torch.tensor(IMAGE_COUNTS))
        self.register_buffer('slot_index',index,persistent=False)

    def motor_tokens(self,sensors):
        if sensors.ndim!=2 or sensors.shape[1]!=2255:
            raise ValueError('Expected ten motor packets followed by the last command')
        x = ((sensors-self.mean)/self.std).clamp(-6.,6.)
        channels = x[:,:-45].reshape(-1,10,221).split([45,45,45,10,10,33,33],dim=-1)
        tokens = [encoder(data.flatten(1)) for encoder,data in zip(self.proprio,channels[:5],strict=True)]
        tokens += [self.tactile(hand.flatten(1)) for hand in channels[5:]]
        tokens.append(self.previous(x[:,-45:]))
        return torch.stack(tokens,dim=1)+self.modality[2:]

    def stream(self) -> ArchiveStream:
        return ArchiveStream(self)

    def image_lags(self):
        return self.lag.index_select(1,self.slot_index)

    def decode(self,images,motors):
        raise ValueError('Version 10 requires ordered episode histories, not fixed windows')

    def sequence(self,vision,sensors,weights=None):
        if vision.ndim!=4 or sensors.ndim!=3 or vision.shape[:2]!=sensors.shape[:2] or not vision.size(1):
            raise ValueError('Expected a nonempty batch of complete causal histories')
        b,t = vision.shape[:2]
        if weights is None:
            weights = history_weights(sensors)
        full = current_grid(self.image_tokens(vision.flatten(0,1)))
        medium = recent_grid(full).unflatten(0,(b,t))
        old = collect(weights[:,:,:ARCHIVE],archive_grid(medium)).flatten(1,2)
        recent = collect(weights[:,:,ARCHIVE:],medium).flatten(1,2)
        memory = torch.cat([old,recent,full],dim=1)+self.image_lags().squeeze(2)
        motors = self.motor_tokens(sensors.flatten(0,1)).unflatten(0,(b,t))
        x = self.decode_queries(self.queries.expand(b*t,-1,-1),motors,memory,weights)
        return (self.head(x)*self.scale).unflatten(0,(b,t))

    def forward(self,vision,sensors):
        return self.sequence(vision,sensors)[:,-1]


def load_dense(path,device='cuda'):
    record = torch.load(path,weights_only=True,map_location='cpu')
    classes = {SCHEMA:DenseStudent,STREAM_SCHEMA:StreamingStudent,ARCHIVE_SCHEMA:ArchiveStudent}
    if record['schema'] not in classes:
        raise ValueError('Not a native grid policy')
    model = classes[record['schema']]()
    model.load_state_dict(record['student'])
    return model.eval().to(device)
