"""Offline visual counterfactuals, never changes to a live solver or actor.

One stationary robot and two physically rendered machine indicator states.
Everything except that visible material (including coffee) is held fixed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.head_camera import capture
from experiments.common.cell_data import pack, unpack
from experiments.common.cell_view import Eyes
from experiments.common.press_cell import Station
from experiments.stable.stable_sight import crop


def colors(eyes, model, bed):
    rgb = []
    for dose in (1.,.98):
        eyes.view.set(model,bed.surface(),dose,0)
        rgb.append(model.geom('run_lamp').rgba.copy())
    return rgb


def pairs(source, dest):
    if dest.exists():
        raise FileExistsError(dest)
    info = json.loads((source/'initial.json').read_text())
    cfg = Station.from_record(info['domain'])
    if cfg.seed >= 1000000000:
        raise ValueError('Reserved evaluation scene')
    with np.load(source/'world.npz') as data:
        q = data['qpos']
        dose = data['dose']
    m, bed = cfg.build()
    eyes = Eyes(m)
    rng = np.random.default_rng([cfg.seed,6732])
    samples = []
    try:
        options = colors(eyes,m,bed)
        # Include the approach, late press and withdrawal configurations. No
        # outside labels reach the network. The crop excludes the coffee bed.
        indices = np.r_[np.arange(0,15000,600),np.arange(15000,20800,100),np.arange(20800,28000,600)]
        for t in indices:
            pose = q[t].copy()
            pose[22:24] += rng.normal(0.,.004,2)
            eyes.frame(pose, bed.surface(), 0.,t)
            pair = []
            for color in options:
                m.geom('run_lamp').rgba[:] = color
                image = capture(eyes.view,eyes.data).rgb
                noisy = unpack(pack(image,cfg.noise,np.random.default_rng([cfg.seed,235,int(t)])))
                pair.append(crop(noisy)[:,32:64,:32].copy())
            samples.append(pair)
    finally:
        eyes.close()
    images = np.stack(samples)
    active = (dose[indices-1]>0.) & (dose[indices-1]<1.)
    with dest.open('xb') as f:
        np.savez_compressed(f, pairs=images, seed=cfg.seed, exposure=indices, active=active)
    delta = abs(images[:,0].astype(int)-images[:,1]).sum(axis=(1,2,3,4))
    print(cfg.seed,len(images),np.percentile(delta,[0,50,100]), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('dest',type=Path)
    pairs(**vars(p.parse_args()))
