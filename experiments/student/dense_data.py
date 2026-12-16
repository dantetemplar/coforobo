"""Matched prefix collection for native 12x16 image tokens, no scene state in cache."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import copy

import cv2
import numpy as np
import torch
from coforobo_h2 import drives

from coforobo.env.bare import BareStation
from coforobo.perception import stereo_rgbd as stereo
from coforobo.policy.pickup_bc import park
from experiments.probes.bare_student import _encode_rgb, _las2_depth_batch, decode_rgb
from experiments.student.drive_fit import knots, load_item
from experiments.student.physical import DriveCell, history
from experiments.student.vision import encode

FRAMES = 96


def collect(root,domain,receipt,las):
    cfg = BareStation.from_record(domain)
    info = receipt['latency']
    if not info['accepted'] or not info['audit']['physical'] or info['source']!=receipt['sha256']:
        raise ValueError('Missing audited latency replay')
    motor = load_item(root,info)
    if set(motor)!={'sensors','desired','trim'}:
        raise ValueError('Unexpected label channels')
    m,bed = cfg.build(fixed=True)
    drives.apply(m)
    q = park(m)
    q[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = DriveCell(cfg,m,bed,q)
    noise = np.random.default_rng([cfg.seed,312])
    states,observations = [],[]
    ticks = cfg.rgb_lag_ms+torch.arange(FRAMES)*100
    # Replay verified commands in the plant for offline rendering only. Both
    # cameras and motor packets must come from this same delayed execution.
    for t in range(int(ticks[-1])+300):
        if t<100*FRAMES and t%100==0:
            if c.dose!=0:
                raise ValueError('Prefix renderer expects an empty basket')
            states.append((c.data.qpos.copy(),c.powder.surface().copy()))
        if t<100*FRAMES and t%100==cfg.rgb_lag_ms:
            observations.append(history(c,noise))
        q[c.pos] = motor['desired'][t].numpy()
        c.trim = motor['trim'][t].numpy().astype(float)
        if error:=c.step(q):
            raise ValueError(f'Prefix replay failed: {error}')
    sensors = torch.stack(observations)
    if not torch.equal(sensors[:,-45:],motor['sensors'][:FRAMES,-45:]):
        raise ValueError('Previous command mismatch')
    g = stereo.Geometry()
    pairs = np.empty((FRAMES,2,g.height,g.match,3),dtype=np.uint8)
    def render(offset):
        eyes = stereo.Eyes(copy(m),g)
        try:
            for i in range(offset,FRAMES,4):
                rng = np.random.default_rng([cfg.seed,4242,i*100])
                pos,surface = states[i]
                pairs[i] = eyes.pair(pos,surface,0.,i*100,cfg.noise,rng)
        finally:
            eyes.close()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(render,range(4)))
    frames = []
    for i in range(0,FRAMES,16):
        rgb,depth = [],[]
        for j in range(i,i+16,4):
            left,right = pairs[j:j+4,0],pairs[j:j+4,1]
            d,ok = _las2_depth_batch(las,left,right,g)
            valid = ok & (d>0)
            mm = np.zeros_like(d,dtype=np.uint16)
            mm[valid] = np.clip(np.rint(stereo.FOCAL*stereo.BASELINE*1000/d[valid]),1,65535).astype(np.uint16)
            depth.extend(mm[:,:,g.margin:])
            rgb.extend(decode_rgb(_encode_rgb(x[:,g.margin:])) for x in left)
        frames.append(encode(np.stack(rgb),np.stack(depth),g.describe(),dense=True))
    result = knots(dict(motor,sensors=sensors,vision=torch.cat(frames),ticks=ticks))
    if result['vision'].shape!=(FRAMES,192,817) or not result['valid'].all():
        raise ValueError('Invalid native feature cache')
    return result


def setup_threads():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
