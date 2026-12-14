"""Offline coordinated IK supervision and least-squares fitting of the existing motor head.

The teacher's right-hand spline uses joint arc length, so its waist path varies
with the parked tamper. Averaging a separately parameterized left arm across
scenes can drive the holder into the mat by millimetres. Compute consistent
left targets at each training waist angle. No robot FK/IK in the actor.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.interpolate import CubicSpline

from coforobo.perception.dino_encoder import digest
from coforobo.world.motion import ik
from coforobo.world.pickup_motion import arm_bounds
from experiments.common.cell_teacher import save
from experiments.stable.late_net import context
from experiments.stable.machine_train import BOUNDARY
from experiments.common.policy import OUT
from experiments.stable.stable_fit import observations
from experiments.stable.stable_net import STRIDE, KNOTS
from experiments.stable.train_stable import angular,complete,extend


def coupled(q0,y):
    m = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    d = mj.MjData(m)
    pose = m.qpos0.copy()
    pose[24:31] = q0
    d.qpos[:] = pose
    mj.mj_kinematics(m,d)
    wrist = d.body('left_hand_mount')
    target = wrist.xpos.copy()
    orientation = wrist.xmat.reshape(3,3).copy()
    grid = np.linspace(0.,.115,121)
    solved = [pose.copy()]
    for value in grid[1:]:
        start = solved[-1].copy()
        start[21] = value
        solved.append(ik(m,start,'left','left_hand_mount',target,orientation,
                         bounds=arm_bounds(m,'left'),orientation_weight=.1,seed_weight=.0001))
    mapping = CubicSpline(grid,np.stack(solved)[:,24:31])
    corrected = mapping(y[:,:,0])

    def movement(data):
        distances = []
        for angles,arm in zip(y[::8],data[::8],strict=True):
            for pitch,goal in zip(angles[::10,0],arm[::10],strict=True):
                d.qpos[21] = pitch
                d.qpos[24:31] = goal
                mj.mj_kinematics(m,d)
                distances.append(np.linalg.norm(d.body('left_hand_mount').xpos-target)*1000)
        return np.percentile(distances,[50,95,100]).tolist()
    return corrected,dict(before_mm=movement(y[:,:,1:8]),after_mm=movement(corrected))


def train(root,source,dest):
    torch.set_num_threads(1)
    base = torch.load(source/'actor.pt',map_location='cpu',weights_only=True)
    if base['axes']!=29 or 'machine' not in base:
        raise ValueError('Need a full visual field')
    visual = root/'visual1'
    y, latent, _, n = observations(root,visual)
    y = complete(root,visual,extend(root,visual,y))
    # Fit the dense readout against exactly the original training encoding;
    # validate ownership before reusing the hidden motor supervision.
    signatures, old = angular(y[:n],latent[:n],base['degree'],dwell=BOUNDARY,expand=context)
    for key in ('weight','bias','whiten'):
        torch.testing.assert_close(base[key],old[key],rtol=0.,atol=1.e-7)
    tail = y[:n,4260:]
    if np.ptp(tail[:,0,1:8],axis=0).max()>1e-6:
        raise ValueError('Expected shared nominal wrist configuration')
    goals,report = coupled(tail[0,0,1:8],tail)
    delta = (goals-tail[:,:,1:8]).reshape(n,-1)
    factors = context(latent[:n],base['degree']) @ base['whiten'].numpy()
    projected = (factors.T @ delta/n).reshape(factors.shape[1],-1,7)
    changes = np.zeros((len(projected),y.shape[1],7))
    changes[:,4260:] = projected
    windows = np.arange(0,y.shape[1],STRIDE*10)[:,None]+np.arange(KNOTS)
    labels = changes[:,windows.clip(max=y.shape[1]-1)].transpose(1,0,2,3)
    labels = np.vstack([labels,np.zeros_like(labels[:1])]).reshape(len(signatures),-1)
    # Smallest update to the learned projection that fits the changed goals.
    design = np.column_stack((signatures,np.ones(len(signatures))))
    update = np.linalg.pinv(design,rcond=1e-7) @ labels
    peak = float(abs(design @ update-labels).max())
    if peak>1e-6:
        raise ValueError('Inconsistent coordinated supervision')
    weight = base['weight'].reshape(len(signatures[0]),-1,29)
    weight[:,:,1:8] += torch.tensor(update[:-1].reshape(len(weight),-1,7),dtype=weight.dtype)
    base['bias'].reshape(-1,29)[:,1:8] += torch.tensor(update[-1].reshape(-1,7),dtype=weight.dtype)
    dest.mkdir(exist_ok=False,parents=True)
    with (dest/'actor.pt').open('xb') as f:
        torch.save(base,f)
    report.update(base=digest(source/'actor.pt'),plans=n,max_regression_error_rad=peak,
                  max_relabel_rad=float(abs(delta).max()))
    save(dest/'fit.json',report)
    print(report,flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','source','dest'):
        p.add_argument(key,type=Path)
    train(**vars(p.parse_args()))
