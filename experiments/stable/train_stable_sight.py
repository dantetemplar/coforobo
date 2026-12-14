"""Offline visual motor regression and an independent wrist-space error audit."""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.perception.dino_encoder import SHA256, Dino
from experiments.common.cell_teacher import save
from experiments.common.policy import OUT
from experiments.stable.stable_sight import WIDTHS, features, patches


def metric(model, group, targets):
    # Kinematics of commanded robot links only, never the object's geometry.
    data = mj.MjData(model)
    body = 'left_hand_mount' if group < 2 else 'right_hand_mount'
    offset = np.array([.094, -.074, 0.]) if group < 2 else np.array([.100, .0365, 0.])
    angles = data.qpos[24:31] if group < 2 else data.qpos[38:45]
    result = []
    for q in targets:
        angles[:] = q
        mj.mj_kinematics(model, data)
        link = data.body(body)
        point = link.xpos+link.xmat.reshape(3,3) @ offset
        result.append(np.r_[point*1000., 48.*link.xmat])
    return np.stack(result)


def compress(a, n, width):
    # Very low-dimensional joint variations. Compute all statistics on train only.
    centered = a-a[:n].mean(0)
    _, s, axes = np.linalg.svd(centered[:n], full_matrices=False)
    basis = axes[:width].T*np.sqrt(n)/s[:width]
    return centered @ basis, basis


def error(code, truth, width):
    # Euclidean mm; rotation chord scaled separately; never a task success score.
    delta = (code-truth[0]) @ np.linalg.pinv(truth[1])
    return dict(tcp_mm=np.percentile(np.linalg.norm(delta[:, :3], axis=1), [50,95,100]).tolist(),
                angle_deg=np.percentile(np.degrees(np.linalg.norm(delta[:, 3:], axis=1)/(48*np.sqrt(2))),
                                        [50,95,100]).tolist(), dimensions=width)


def fit(region, train, rgb, z, codes, basis):
    n = train*5
    width = WIDTHS[region]
    targets = np.repeat(codes[:train], 5, axis=0)
    fine, coarse = features(rgb, z, region)
    mu = np.hstack((fine[:n].mean(0), coarse[:n].mean(0)))
    x = np.hstack((fine,coarse))-mu
    norm = np.array([np.linalg.norm(t[:n])/np.sqrt(n) for t in (x[:, :fine.shape[1]], x[:, fine.shape[1]:])])
    validation = (codes[train:], basis)
    best, rows = None, []
    for gain in (.08, .3):
        scale = np.repeat([1./norm[0],gain/norm[1]], [fine.shape[1],coarse.shape[1]]).astype('f')
        f = x*scale
        gram = (f[:n] @ f[:n].T).astype(float)
        test = (f[n:] @ f[:n].T).astype(float)
        for penalty in (.01,.001,.0001):
            alpha = np.linalg.solve(gram+np.eye(n)*penalty, targets)
            pred = (test @ alpha).reshape(-1,5,width)
            result = error(pred.mean(1), validation, width)
            objective = np.mean(np.square(pred.mean(1)-validation[0]))
            rows.append(dict(dino_gain=gain, ridge=penalty, mse=float(objective), mean5=result,
                             first=error(pred[:,0],validation,width)))
            if best is None or objective < best[0]:
                w = ((f[:n].T @ alpha)*scale[:,None]).astype('f')
                best = (objective, w, len(rows)-1)
    _, w, index = best
    estimate = (x @ w).reshape(-1,5,width)
    print(region, 'best', rows[index], flush=True)
    return mu, w, estimate, dict(selected=index, candidates=rows)


def load(root):
    images, keys, poses = [], [], []
    for i in range(5):
        with np.load(root/f'shard{i}'/'examples.npz') as data:
            y = data['goals']
            poses.append(np.stack([y[:,320,17:24],y[:,1190,17:24],data['right']],axis=1))
            images.append(data['rgb'])
            keys.extend(data['seeds'].tolist())
    if len(set(keys)) != len(keys) or max(keys) >= 1000000000:
        raise ValueError('Duplicate or reserved key')
    return len(keys)-len(images[-1]), np.vstack(images).reshape(-1,2,144,176,3), np.vstack(poses), keys


def train(root, dest, gpu):
    dest.mkdir(exist_ok=False, parents=True)
    torch.set_num_threads(1)
    n, rgb, poses, seeds = load(root)
    print('training',n,'validation',len(seeds)-n,flush=True)
    model = mj.MjModel.from_xml_path(str(OUT.parent/'wbc_pickup_h2.xml'))
    encoder = Dino()
    if gpu:
        encoder.accelerate(graph=False)
    z = np.concatenate([patches(encoder, rgb[k:k+12]) for k in range(0,len(rgb),12)])
    outputs = dict(dino=SHA256)
    codes, predictions, reports = [], [], []
    for i, width in enumerate(WIDTHS):
        fk = metric(model, i, poses[:, i])
        code, basis = compress(fk, n, width)
        codes.append(code)
        mu, w, estimate, report = fit(i, n, rgb, z, code, basis)
        outputs[f'mean{i}'], outputs[f'w{i}'] = mu, w
        predictions.append(estimate)
        reports.append(report)
    with (dest/'visual.npz').open('xb') as f:
        np.savez_compressed(f, **outputs)
    with (dest/'supervision.npz').open('xb') as f:
        np.savez_compressed(f, latent=np.hstack(codes), predicted=np.concatenate(predictions,axis=2),
                            seeds=seeds, train=n)
    save(dest/'fit.json',dict(train=n, validation=len(seeds)-n, metrics=reports))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--gpu',action='store_true')
    train(**vars(p.parse_args()))
