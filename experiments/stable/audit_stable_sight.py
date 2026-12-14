"""Independent audit on actual H2 exposures. Commanded wrist metrics, not physical lifts."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_data import unpack
from experiments.common.cell_teacher import PROFILES, save
from experiments.common.policy import OUT
from experiments.common.press_cell import Station
from experiments.stable.stable_examples import labels
from experiments.stable.stable_sight import Stereo, WIDTHS
from experiments.common.tool_geometry import load
from experiments.stable.train_stable_sight import metric


def audit(root, dest, gpu):
    torch.set_num_threads(1)
    net = Stereo(dest/'visual.npz', gpu=gpu)
    base = root.parent/'spatial_01'
    index = json.loads((base/'index.json').read_text())
    data = [item for item in index['episodes'] if item['source']=='held-ik']
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    with np.load(dest/'supervision.npz') as w:
        z = w['latent'][:int(w['train'])]
    actual = []
    for i in range(4):
        with np.load(root/f'shard{i}'/'examples.npz') as src:
            y = src['goals']
            actual.append(np.stack([y[:,320,17:24], y[:,1190,17:24], src['right']],axis=1))
    targets = np.vstack(actual)
    groups = np.split(z,np.cumsum(WIDTHS[:-1]),axis=1)
    decode = []
    for i, group in enumerate(groups):
        # Fit an offline-only map to physical robot link units and compare with
        # commanded FK directly, including residual outside the compressed span.
        features = np.column_stack([np.ones(len(z)), group])
        decode.append(np.linalg.lstsq(features, metric(m, i, targets[:,i]),rcond=None)[0])
    results = []
    for item in data:
        path = base/item['data']
        if digest(path) != item['sha256']:
            raise ValueError('Modified physical record')
        with np.load(path) as src:
            offs = src['offset'][:6]
            buf = src['jpeg'][:offs[-1]]
            code = np.stack([net.read(unpack(buf[a:b])) for a,b in zip(offs[:-1],offs[1:],strict=True)])
            y = src['desired']
        seed = item['seed']
        cfg = Station.draw(seed)
        world, _ = cfg.build()
        g, hand = labels(world, cfg, load(PROFILES)['left'])
        np.testing.assert_allclose(g[:2500], y[:25000:10], atol=1e-6)
        np.testing.assert_allclose(hand, y[41250,31:38],atol=1e-6)
        row = dict(seed=seed, split=item['split'], metrics=[])
        for i, (part, q) in enumerate(zip(np.split(code,np.cumsum(WIDTHS[:-1]),axis=1),
                                        (g[320,17:24], g[1190,17:24],hand),strict=True)):
            est = np.column_stack([np.ones(len(part)),part]) @ decode[i]
            delta = est-metric(m,i,q[None])
            row['metrics'].append(dict(each_mm=np.linalg.norm(delta[:,:3],axis=1).tolist(),
                                        mean5_mm=float(np.linalg.norm(delta.mean(0)[:3])),
                                        mean5_deg=float(np.degrees(np.linalg.norm(delta.mean(0)[3:])/(48*np.sqrt(2))))))
        results.append(row)
        print(seed, np.round([t['mean5_mm'] for t in row['metrics']],3), flush=True)
    save(dest/'physical_views.json', results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--gpu',action='store_true')
    audit(**vars(p.parse_args()))
