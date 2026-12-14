"""Offline audit of how much IK target variation is predictable from visual motor factors.

This produces metrics only. Never replay a teacher or an action curve in deployment.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.cell_teacher import save
from experiments.common.policy import OUT
from experiments.stable.stable_net import components
from experiments.stable.train_stable_sight import metric

# Offline sampling of the teacher only. These numbers must not be used by a controller.
PROBES = {'align':160, 'grasp':320, 'lift':590, 'insert':800, 'seat':1190, 'button':1570}


def observations(root, visual):
    y, seeds = [], []
    for i in range(5):
        with np.load(root/f'shard{i}'/'examples.npz') as data:
            y.append(data['goals'][:,:,17:38])
            seeds.extend(data['seeds'].tolist())
    with np.load(visual/'supervision.npz') as src:
        np.testing.assert_array_equal(src['seeds'], seeds)
        n = int(src['train'])
        if n != len(seeds)-len(y[-1]):
            raise ValueError('Different validation split')
        return np.vstack(y), src['latent'], src['predicted'], n


def audit(root, visual):
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    y, truth, pred, n = observations(root, visual)
    results = []
    for degree in (3,4,5):
        f = components(truth[:n],degree)
        sampled = y[:,list(PROBES.values())]
        w = np.linalg.lstsq(f,sampled[:n].reshape(n,-1),rcond=1e-8)[0]
        for name, z in [('ideal_motor',truth[n:]),('stereo',pred[n:].mean(1))]:
            estimate = (components(z,degree) @ w).reshape(sampled[n:].shape)
            row = dict(degree=degree, features=f.shape[1], signal=name, scores={})
            for k, point in enumerate(PROBES):
                group = 2 if point=='button' else 0
                joints = slice(14,21) if group else slice(0,7)
                eq = estimate[:,k,joints]
                tq = sampled[n:,k,joints]
                residual = metric(m,group,eq)-metric(m,group,tq)
                # Orientation from chord length of commanded rotation matrices.
                chord = np.linalg.norm(residual[:,3:],axis=1)/(96*np.sqrt(2.))
                angle = np.degrees(2*np.arcsin(chord.clip(0.,1.)))
                row['scores'][point] = dict(tcp_mm=np.percentile(np.linalg.norm(residual[:,:3],axis=1),
                                                                [50,95,100]).tolist(),
                                            angle_deg=np.percentile(angle,[50,95,100]).tolist(),
                                            peak_mrad=float(abs(eq-tq).max()*1000))
            results.append(row)
            print(name,degree, [round(v['tcp_mm'][1],3) for v in row['scores'].values()],flush=True)
    save(visual/'command_audit.json', dict(train=n, validation=len(y)-n, results=results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('visual',type=Path)
    audit(**vars(p.parse_args()))
