"""Frozen StereoPatch inputs. Same feature path for JPEG export and live stereo."""
from __future__ import annotations

import os
import time
from functools import lru_cache
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.lerobot21 import checksum
from coforobo.perception.stereopatch import Grid
from coforobo.util import digest
from experiments.probes.bare_student import StudentEpisode
from experiments.probes.probe_stereopatch import (
    DEFM_LAYERS,
    DEFM_NAME,
    DINO_LAYERS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    patch_positions,
)

GRID = Grid(4, 5)
BACKBONE = Grid(12, 16)


@lru_cache(maxsize=1)
def models():
    # Optional dependencies installed only in the Modal GPU image.
    create_defm_model = import_module('defm.model_factory').create_defm_model
    AutoModel = import_module('transformers').AutoModel
    dino = AutoModel.from_pretrained('/weights/models/dinov3', local_files_only=True)
    dfm = create_defm_model(DEFM_NAME, pretrained=True, pretrained_path='/weights/models/defm_vit_s14.pth')
    return dino.eval().cuda(), dfm.eval().cuda()


def _dino(img):
    hidden = models()[0](pixel_values=img, output_hidden_states=True).hidden_states
    rt = torch.stack([hidden[i][:,5:] for i in DINO_LAYERS]).mean(0)
    return rt.transpose(1,2).reshape(len(img),384,BACKBONE.height,BACKBONE.width)


def _defm(dep):
    return torch.stack(list(models()[1].get_intermediate_layers(
        dep, n=list(DEFM_LAYERS), reshape=True, return_class_token=False))).mean(0)


@lru_cache(maxsize=2)
def _capture(fn, shape, stride, device):
    # Only the single-frame, fixed-resolution online path replays graphs. No
    # dynamic tail batches or camera threads take part in capture.
    x = torch.empty_strided(shape, stride, device=device, dtype=torch.float32).zero_()
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(x)
    torch.cuda.current_stream(device).wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = fn(x)
    return graph, x, out


def _forward(fn, x):
    if len(x) != 1 or os.environ.get('COFOROBO_GRAPHS', '1') == '0':
        return fn(x)
    graph, static, out = _capture(fn, x.shape, x.stride(), x.device)
    static.copy_(x)
    graph.replay()
    return out.clone()


@torch.inference_mode()
def encode(rgb: np.ndarray | torch.Tensor, depth_mm: np.ndarray | torch.Tensor,
           geometry: dict, *, dense=False) -> torch.Tensor:
    defm = import_module('defm')
    models()  # Load weights outside graph capture.
    h, w = BACKBONE.height, BACKBONE.width
    img = torch.as_tensor(rgb, device='cuda').permute(0, 3, 1, 2).float()/255.
    img = F.interpolate(img, (h*16,w*16), mode='bilinear', align_corners=False)
    img = (img-img.new_tensor(IMAGENET_MEAN)[None,:,None,None])/img.new_tensor(IMAGENET_STD)[None,:,None,None]
    depth = torch.as_tensor(depth_mm, device='cuda').float()*.001
    mask = (depth > 0).float()
    size = (h*14,w*14)
    dep = defm.preprocess_depth_batch(depth, target_size=size, patch_size=14, device=depth.device).float()
    dep *= F.interpolate(mask[:,None], size=size, mode='nearest')
    grid = BACKBONE if dense else GRID
    xyz, valid = patch_positions(depth, mask, grid, geometry)
    with torch.autocast('cuda',dtype=torch.bfloat16,cache_enabled=False):
        rt = _forward(_dino, img)
        dt = _forward(_defm, dep)
    if len(dt) != len(rt):
        raise ValueError(f'Batch mismatch: {rt.shape} {dt.shape} {dep.shape} {depth.shape}')
    if dense:
        if rt.shape != dt.shape or tuple(rt.shape[1:]) != (384,h,w):
            raise ValueError('Expected native patch grids from both encoders')
        patches = torch.cat([rt.float(),dt.float()],1)
    else:
        patches = torch.cat([F.adaptive_avg_pool2d(x.float(), (GRID.height,GRID.width)) for x in (rt,dt)],1)
    out = torch.cat([patches.flatten(2).transpose(1,2), xyz, valid], -1).half().cpu()
    if not torch.isfinite(out).all():
        raise ValueError('Nonfinite visual features')
    return out


def cache(source: Path, folder: Path, info: dict):
    start = time.monotonic()
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder/(source.name+'.pt')
    if dest.exists():
        return torch.load(dest,map_location='cpu',weights_only=True)['report']
    actual = checksum(source) if (source/'meta/info.json').exists() else digest(source/'data.npz')
    if actual != info['data_sha256']:
        raise ValueError('Student archive checksum mismatch')
    ep = StudentEpisode(source)
    if ep.recording is not None and ep.recording.depth_key!='observation.images.depth_mm':
        raise ValueError('Privileged depth is not a student policy observation')
    t = ep.decisions
    if ep.recording is not None:
        r = ep.recording
        prev = r.state[:,-45:]
        inputs = np.column_stack((r.history.reshape(len(t),-1),prev))
        commands,masks = zip(*(r.targets(i,servo=True) for i in range(len(t))),strict=True)
        target = np.stack(commands)-prev[:,None]
        valid = np.stack(masks)
        n = r.samples
    else:
        n = len(ep.desired)
        history = np.maximum(0,t[:,None]-ep.lag-10*np.arange(9,-1,-1))
        idx = t[:,None]+np.arange(19,300,20)
        prev = ep.desired[t-1]
        target = ep.desired[idx.clip(max=n-1)]-prev[:,None]
        valid = idx<n
        inputs = np.column_stack((ep.channels[history].reshape(len(t),-1),prev))
    if not np.array_equal(t,np.arange(ep.rgb_lag,n,100)) or inputs.shape[1]!=2255:
        raise ValueError('Sensor or frame schema changed')
    features = []
    for i in range(0,len(t),32):
        rgb = np.stack([ep.frame(j)[0] for j in range(i,min(i+32,len(t)))])
        features.append(encode(rgb,ep.depth_mm[i:i+len(rgb)],info['geometry']))
    report = dict(name=source.name, decisions=len(t), data_sha256=info['data_sha256'],
                  seconds=time.monotonic()-start, shape=[len(t),GRID.tokens,817])
    item = dict(report=report, vision=torch.cat(features), sensors=torch.from_numpy(inputs).float(),
                delta=torch.from_numpy(target).float(), valid=torch.from_numpy(valid))
    with dest.open('xb') as f:
        torch.save(item,f)
    return report
