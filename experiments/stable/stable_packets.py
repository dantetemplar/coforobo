"""Training-only hardware packets and live visual motor codes from screened records."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_data import Episode
from experiments.stable.stable_sight import Stereo, crop, patches, features


def collect(spatial, visual, dest, gpu):
    torch.set_num_threads(1)
    net = Stereo(visual,gpu=gpu)
    dest.mkdir(exist_ok=False, parents=True)
    index = json.loads((spatial/'index.json').read_text())
    for row in index['episodes']:
        if row['source'] != 'held-ik' or row['split'] != 'train':
            continue
        path = spatial/row['data']
        if digest(path) != row['sha256']:
            raise ValueError('Altered record')
        ds = Episode(path)
        images, signals, motors, codes = [], [], [], []
        for k in range(len(ds)):
            x, _, _ = ds.sample(k)
            images.append(crop(x['rgb']))
            signals.append(x['sensors'][-1])
            motors.append(x['previous'])
            if len(images)==12 or k==len(ds)-1:
                batch = np.stack(images)
                z = patches(net.encoder,batch)
                codes.append(np.hstack([(np.hstack(features(batch,z,i))-mu) @ w
                                        for i,(mu,w) in enumerate(net.params)]))
                images.clear()
        values = np.vstack(codes)
        with (dest/(str(row['seed'])+'.npz')).open('xb') as f:
            np.savez_compressed(f, sensors=signals, previous=motors, raw=values, visual=digest(visual),
                                source=row['sha256'])
        print(row['seed'],len(values),np.round(abs(values[:18]-values[:5].mean(0)).max(1),2),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('spatial','visual','dest'):
        p.add_argument(k,type=Path)
    p.add_argument('--gpu',action='store_true')
    collect(**vars(p.parse_args()))
