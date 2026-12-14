"""Offline differential angular supervision near the pressure contact.

The teacher labels include true tool rotations and displacement. Rigid virtual
perturbations are *training examples*, not successful physical trials. Runtime
is a linear readout of packet histories and relative bare wrist FK.
"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.grip.grip_observability import sample
from experiments.grip.pair_feedback import Arms,relative


def project(frames,v):
    return (frames @ v[...,None])[...,0]


def augment(row,arms,repeat,seed):
    rng = np.random.default_rng(seed)
    count = len(row['ids'])
    n = count*repeat
    # Keep one unmodified copy. The remaining copies vary the observed wrists
    # and gripped items together, without changing the finger pressure pattern.
    noise = rng.normal(size=(n,6))*[1.2,1.2,.7,.008,.008,.008]
    noise[:count] = 0.
    dr = Rotation.from_rotvec(noise[:,3:]).as_matrix()
    p = np.tile(row['wrist'],(repeat,1,1))
    r = np.tile(row['frames'],(repeat,1,1,1))
    pt = np.tile(row['y'],(repeat,1,1))
    right = p[:,1]+project(r[:,1],pt[:,1,:3])
    p[:,1] = right+noise[:,:3]+project(dr,p[:,1]-right)
    r[:,1] = dr @ r[:,1]
    centres = p+project(r,pt[:,:,:3])
    normals = project(r,pt[:,:,3:])
    diff = centres[:,1]-centres[:,0]
    z = normals[:,0]
    lateral = diff-z*np.sum(diff*z,axis=1,keepdims=True)
    rotation = np.cross(normals[:,1],z)
    correction = -lateral+np.cross(rotation,p[:,1]-centres[:,1])
    geom = relative(p,r)
    # Observation layout is q(14), torque(14), taxels(66), at each bandwidth.
    tactile = row['x']
    parts = [tactile[:,:,:,a:b].transpose(0,2,1,3).reshape(count,3,-1)
             for a,b in ((0,7),(7,14),(14,47))]
    x = np.concatenate(parts,axis=2).reshape(count,-1)
    features = np.column_stack((geom,np.tile(x,(repeat,1))))
    # Jacobian of the robot link used in supervision only. Output is mrad.
    with np.load(row['file']) as data:
        q = data['q'][row['ids']]
    m,d = arms.model,arms.data
    jac = np.empty((6,m.nv))
    inverse = []
    for angles in q:
        arms.forward(angles)
        mj.mj_comPos(m,d)
        mj.mj_jacBody(m,d,jac[:3],jac[3:],arms.links[1])
        inverse.append(np.linalg.pinv(jac[:,37:44]))
    mapping = np.tile(np.stack(inverse),(repeat,1,1))
    y = project(mapping,np.column_stack([correction,1000*rotation]))
    return features,y,mapping,lateral


def rows(root,arms,patterns):
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if not path.is_dir():
                continue
            item = sample(path,arms.model)
            if item is not None:
                item['file'] = path/('labels.npz' if (path/'labels.npz').exists() else 'packets.npz')
                yield item


def solve(train,arms,penalty):
    batches = [augment(r,arms,6,44310+i)[:2] for i,r in enumerate(train)]
    x,y = [np.vstack(v) for v in zip(*batches,strict=True)]
    mu = x.mean(0)
    minimum = np.r_[np.full(12,.15),np.tile(np.repeat([.00025,.025,.12],[14,14,66]),3)]
    scale = np.maximum(minimum,x.std(0))
    z = (x-mu)/scale
    z = np.column_stack((z,np.ones(len(z))))
    reg = np.repeat([.1,penalty,0.],[12,z.shape[1]-13,1])
    weight = np.linalg.solve(z.T @ z+np.diag(reg),z.T @ y)
    return mu,scale,weight


def evaluate(fit,row,arms):
    mu,scale,weight = fit
    x,y,mapping,lat = augment(row,arms,1,0)
    pred = np.column_stack([((x-mu)/scale).clip(-6.,6.),np.ones(len(x))]) @ weight
    # First-order error of the correction, NOT a change to any physics state.
    local = project(np.linalg.pinv(mapping),pred-y)
    lever = project(row['frames'][:,1],row['y'][:,1,:3])
    residual = local[:,:3]+np.cross(local[:,3:]*.001,lever)
    basis = row['basis']
    err = np.linalg.norm(project(basis,residual)[:,:2],axis=1)
    return dict(seed=row['seed'],samples=len(x),mae_mrad=float(abs(pred-y).mean()),
                previous_mm=np.percentile(np.linalg.norm(lat,axis=1),[50,95,100]).tolist(),
                linearized_mm=np.percentile(err,[50,95,100]).tolist())


def train(root,base,dest,penalty,gain):
    torch.set_num_threads(1)
    arms = Arms()
    data = list(rows(root,arms,('stroke?','vstroke?','tstroke?','ustroke[023]','together?','tuned?')))
    test = list(rows(root,arms,('sides0_?','sides1_?')))
    if not test or set(r['seed'] for r in data)&set(r['seed'] for r in test):
        raise ValueError('Require disjoint probe scenes')
    fit = solve(data,arms,penalty)
    stats = {r['name']:evaluate(fit,r,arms) for r in test}
    for k,v in stats.items():
        print(k,np.round(v['previous_mm'],3),np.round(v['linearized_mm'],3),flush=True)
    dest.mkdir(exist_ok=False,parents=True)
    state = {k:torch.from_numpy(a) for k,a in zip(('mean','scale','weights'),fit,strict=True)}
    with (dest/'hand.pt').open('xb') as f:
        torch.save(dict(**state,base=str(base),sha256=digest(base),relative=True,gain=gain),f)
    save(dest/'fit.json',dict(train=[r['name'] for r in data],seeds=sorted(set(r['seed'] for r in data)),
                              tests=stats,penalty=penalty,gain=gain,diagnostic='first-order, not physical'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('root','base','dest'):
        p.add_argument(key,type=Path)
    p.add_argument('--penalty',type=float,default=80.)
    p.add_argument('--gain',type=float,default=.012)
    train(**vars(p.parse_args()))
