"""Offline regularizer for the visual joint subspace; no object or wrist FK at deployment."""
import argparse
from itertools import combinations_with_replacement
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from experiments.common.cell_teacher import save


def polynomial(x):
    columns = [np.ones(len(x))]
    for degree in range(1, 6):
        for ids in combinations_with_replacement(range(3), degree):
            columns.append(x[:, ids].prod(-1))
    return np.column_stack(columns)


def denoise(x, chart):
    latent = x @ chart['compress']
    # Bound extrapolation in the learned motor chart, without a template lookup.
    latent = np.clip(latent, chart['low'], chart['high'])
    return polynomial(latent) @ chart['decode']


def train(root, source, dest):
    # The metric measures FK of the commanded robot joints ONLY. No object labels.
    from experiments.common.policy import OUT
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    d = mj.MjData(m)

    def metric(q):
        d.qpos[24:31] = q
        mj.mj_kinematics(m, d)
        link = d.body('left_hand_mount')
        centre = link.xpos+link.xmat.reshape(3, 3) @ [.094, -.074, 0.]
        return np.r_[1000*centre, 40.5*link.xmat]

    with np.load(root/'sight.npz') as data:
        mu, components = data['center'][320], data['components'][:, 320]
    with np.load(root/'latent.npz') as data:
        y = data['codes']
        valid = data['predicted'][len(y):, :2].mean(1)
    x = np.stack([metric(q) for q in mu+y@components])
    u, _, _ = np.linalg.svd(x-x.mean(0), full_matrices=False)
    compress = y.T@u[:, :3]/np.sqrt(len(y))
    a = y @ compress
    decode = np.linalg.lstsq(polynomial(a), y, rcond=1e-8)[0]
    chart = dict(compress=compress, decode=decode, low=a.min(0), high=a.max(0))
    truth = np.load(root/'ik/4.npz')['goals'][:, 320, 17:24]
    stats = {}
    for label, code in [('raw', valid), ('chart', denoise(valid, chart))]:
        error = np.stack([metric(p)-metric(q) for p, q in zip(mu+code@components, truth, strict=True)])
        stats[label] = dict(tcp_mm=np.percentile(np.linalg.norm(error[:, :3], axis=1), [50, 95, 100]).tolist(),
                            z_mae_mm=float(abs(error[:, 2]).mean()))
    dest.mkdir(exist_ok=False, parents=True)
    state = torch.load(source/'actor.pt', map_location='cpu', weights_only=True)
    state['chart'] = {k: torch.from_numpy(v) for k, v in chart.items()}
    with (dest/'actor.pt').open('xb') as f:
        torch.save(state, f)
    save(dest/'chart.json', stats)
    print(stats)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root','source','dest'):
        p.add_argument(name, type=Path)
    train(**vars(p.parse_args()))
