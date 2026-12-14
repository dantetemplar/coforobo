"""Offline causal probe: same learner state and wrist estimate, alternate only image patch."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.common.cell_teacher import save
from experiments.stable.stable_net import Field, LAGS, Machine, components


@torch.no_grad()
def probe(root, version, dest):
    torch.set_num_threads(1)
    state = torch.load(root/version/'actor.pt', map_location='cpu',weights_only=True)
    sensor = Machine().eval()
    sensor.load_state_dict(state['machine'])
    net = Field(sight=True).eval()
    net.load_state_dict(state['net'])
    chart = state['whiten'].numpy()
    with np.load(root/'machine1/3.npz') as data:
        paired = data['pairs']
        indices = data['exposure']
    results = []
    for i in range(3):
        with np.load(root/f'react{i}'/'observations.npz') as obs:
            x = np.concatenate((obs['sensors'][:,-1],obs['previous'][:,17:38]),axis=1)
            for k in (156,192):
                if k>=len(x):
                    break
                history = torch.tensor(x[k-np.asarray(LAGS)])[None].expand(3,-1,-1)
                original = obs['rgb'][k,:,32:64,:32]
                pair = paired[np.flatnonzero(indices==100*k)[0]]
                views = sensor(torch.from_numpy(np.concatenate([original[None],pair])))
                code = net(history,views).tanh()
                coefficients = (code @ state['weight']+state['bias']).numpy().reshape(3,len(chart),-1)
                visual = components(obs['estimate'][k:k+1],state['degree']) @ chart
                curves = (visual @ coefficients).reshape(3,-1,21)
                jump = 1000*abs(curves[:,0]-x[k,-21:]).max(axis=1)
                movement = 1000*abs(curves[:,-1]-x[k,-21:]).max(axis=1)
                print(i,k,'start',jump.round(3),'end',movement.round(3))
                results.append(dict(source=i,window=k,order=['as_recorded','off','on'],
                                    start_mrad=jump.tolist(),end_mrad=movement.tolist()))
    save(dest,results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('version')
    p.add_argument('dest',type=Path)
    probe(**vars(p.parse_args()))
