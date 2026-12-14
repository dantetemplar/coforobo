"""Offline distillation: stereo pixels and proprioception -> H2 joint chunks.

Scene labels are used only to query the existing offline BC teacher. Neither
pose supervision nor any teacher weights are required by the deployed actor.
"""
import json

import numpy as np
import torch
from scipy.interpolate import BSpline

from coforobo.perception.dino_chunks import CHUNK, HISTORY, STRIDE, CHECKPOINT, Vision, expand
from coforobo.perception.dino_encoder import OUT
from coforobo.perception.dino_features import TRAIN
from coforobo.policies.motor_policy import basis
from coforobo.perception.stereo_model import CENTER, SCALE


def demonstrations():
    with np.load(OUT / 'policy/policy_images.npz') as data:
        contexts = basis((data['labels'] - CENTER) / SCALE)
    with np.load(OUT / 'policy/motor_bc.npz') as data:
        teacher = BSpline(data['knots'], data['weights'].transpose(1, 0, 2), 3)
        end = data['knots'][-1]
        start = data['start']
    with np.load(OUT / 'policy/policy_actions.npz') as data:
        sensors, ms = data['measured'], data['ms']
    # Compress variation of the expert's left and right joint vectors, not
    # object coordinates. Only training data determine the action space.
    codes = []
    for t, joints, size in [(5000, slice(17, 24), 4), (15440, slice(31, 38), 2)]:
        q = contexts @ teacher(t)[:, joints]
        q -= q[:TRAIN].mean(0)
        _, s, axes = np.linalg.svd(q[:TRAIN], full_matrices=False)
        codes.append(q @ axes[:size].T * np.sqrt(TRAIN) / s[:size])
    codes = np.hstack(codes)
    design = expand(codes[:TRAIN])
    # Factorized least squares for the joint decoder. Algebraically identical
    # to fitting each of the 121x45 targets of each action chunk directly.
    fit = np.linalg.solve(design.T @ design + .05*np.eye(design.shape[1]), design.T @ contexts[:TRAIN])
    chunks = np.arange(0, end, CHUNK)
    times = (chunks[:, None] + np.arange(0, CHUNK+1, STRIDE)).clip(max=end)
    joint_map = teacher(times).transpose(0, 2, 1, 3)
    values = np.einsum('dc,nctj->ndtj', fit, joint_map, optimize=True)
    # Preserve the intercept exactly for actions that are context independent.
    values += np.einsum('d,ntj->ndtj', np.eye(len(fit))[0]-fit[:, 0], joint_map[:, 0])
    history = np.maximum(0, chunks[:, None] - np.array(HISTORY))
    keys = sensors[:, np.searchsorted(ms, history)]
    return codes, keys, values, start, contexts, joint_map


def train():
    torch.manual_seed(873)
    torch.set_num_threads(3)
    codes, keys, values, start, contexts, joints = demonstrations()
    with np.load(OUT / 'dino/dino_features.npz') as features:
        images = torch.from_numpy(features['features'])
        params = {name: torch.from_numpy(features[name]) for name in ('mean', 'proj')}
    # Full per-patch whitening magnifies near-constant background features:
    # small real changes in head pitch then dominate fine wrist predictions.
    # Downweight low-variance patches, folding scaling into the exported PCA.
    strength = 1 / params['proj'][:, :, 0].norm(dim=1)
    scales = (strength/5).clamp(max=1).pow(1.3)
    params['proj'] *= scales[:, None, None]
    images *= scales.view(1, 3, 2, 10, 12, 1)
    target = torch.tensor(codes, dtype=torch.float32)
    model = Vision()
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
    for epoch in range(100):
        model.train()
        for idx in torch.randperm(TRAIN).split(128):
            x = images[idx]
            output = model(x + .012*torch.randn_like(x))
            loss = (output-target[idx]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        lr.step()
        if epoch % 10 == 9:
            with torch.no_grad():
                model.eval()
                pred = model(images[TRAIN:])
                errors = abs(pred-target[TRAIN:]).mean(0)
                print(epoch+1, 'validation', errors.numpy().round(4), flush=True)
    report = dict(train=TRAIN, validation=len(pred), physical_histories=len(keys),
                  chunk_ms=CHUNK, normalized_mae=errors.tolist())
    # Validation measures joint errors, never tunes the policy on test rollouts.
    for name, time, arm in [('grip', 5000, slice(17, 24)), ('press', 15440, slice(31, 38))]:
        i, t = divmod(time, CHUNK)
        q = expand(pred.numpy()) @ values[i, :, t//STRIDE, arm]
        ref = contexts[TRAIN:] @ joints[i, :, t//STRIDE, arm]
        report[name+'_joint_mae_rad'] = float(abs(q-ref).mean())
    print(report)
    torch.save(dict(**params, vision=model.state_dict(), keys=torch.from_numpy(keys),
                    values=torch.tensor(values, dtype=torch.float32), start=torch.from_numpy(start)), CHECKPOINT)
    (OUT / 'dino/dino_validation.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    train()
