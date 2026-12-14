"""Build strictly causal sensor histories. All teacher access is confined to offline data preparation."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import BSpline

from coforobo.perception.dino_chunks import expand
from coforobo.policies.motor_policy import basis
from coforobo.perception.stereo_model import CENTER, SCALE
from experiments.transformer.attn_net import features, HORIZON, KNOT, KNOTS, LAGS
from experiments.common.policy import OUT

ROOT = OUT/'transformer_01'


def supervision():
    # Sample expert joint targets, not the DINO action keys/values. Factor the
    # joint variation across 1,568 independent poses for a compact loss.
    with np.load(OUT.parent/'policy/policy_images.npz') as data:
        x = basis((data['labels'][:1568]-CENTER)/SCALE)
    with np.load(OUT.parent/'policy/motor_bc.npz') as data:
        teacher = BSpline(data['knots'], data['weights'].transpose(1, 0, 2), 3)
        start = data['start']
        end = data['knots'][-1]
    codes = []
    for t, joints, size in [(5000, slice(17, 24), 4), (15440, slice(31, 38), 2)]:
        u = x @ teacher(t)[:, joints]
        u -= u.mean(0)
        _, s, axes = np.linalg.svd(u, full_matrices=False)
        codes.append(u @ axes[:size].T * np.sqrt(len(u))/s[:size])
    v = expand(np.hstack(codes))
    fit = np.linalg.solve(v.T@v+.05*np.eye(v.shape[1]), v.T@x)
    fit[:, 0] = 0.
    fit[0, 0] = 1.
    at = np.arange(0, 28200, HORIZON)[:, None]+np.arange(KNOTS)*KNOT
    curves = teacher(np.minimum(at, end)).transpose(0, 2, 1, 3)
    coeff = np.einsum('ac,nctj->natj', fit, curves, optimize=True)
    # Centering the target on reset gives constant joints a zero residual.
    coeff[:, 0] -= start
    return start, coeff


def example(folder, start):
    with np.load(folder/'world.npz') as w, np.load(folder/'telemetry.npz') as t:
        if bool(w['interrupted']) or not json.loads((folder/'result.json').read_text())['task_success']:
            raise ValueError(f'Incomplete demonstration: {folder}')
        # motor_codes are the frozen visual encoder's outputs. Only the PRIOR
        # code enters the trunk, never the current teacher choice.
        codes, hold = w['motor_codes'], w['waiting']
        targets, touch = t['desired'], t['touch']
        q, dq, tau, imu = (t[k][::100] for k in ('q', 'dq', 'tau', 'imu'))
    n = len(hold)
    if n != 282 or len(targets) != 100*n:
        raise ValueError('Expected complete 10 Hz record')
    shifted = np.maximum(0, np.arange(n)*100-1)
    # The encoder and IMUs are read at the current decision. Tactile uses
    # only already delivered packets, excluding the packet of the new action.
    averaged = np.zeros((n, 2, 33))
    averaged[1:] = touch.reshape(n, 100, 2, 33)[:-1, -40:].mean(1)
    vision = np.vstack([np.zeros((1, 6)), codes[:-1]])
    previous = targets[shifted]
    previous[0] = start
    x = features(q, dq, tau, imu, averaged, previous, vision)
    # Alignment for imitation labels only, not a feature or an inference input.
    applied = np.cumsum(~hold)-(~hold).astype(int)
    query = (~hold) & (applied % (HORIZON//100) == 0)
    chunk = np.where(query, applied//(HORIZON//100), -1)
    history = np.maximum(0, np.arange(n)[:, None]-LAGS)
    return x[history], hold, chunk, targets[::100]


def export_vision(root):
    import torch
    base = OUT/'student_01'
    def load(path):
        return torch.load(path, weights_only=True, map_location='cpu')
    dino = load(OUT.parent/'dino_chunks.pt')
    vision = {key: dino[key] for key in ('mean', 'proj', 'vision')}
    vision.update(flow=load(OUT.parent/'night/stream_v1.pt')['net'],
                  pickup=load(base/'pickup.pt')['model'], placement=load(base/'visual.pt')['model'])
    with (root/'vision.pt').open('xb') as f:
        torch.save(vision, f)


def prepare(root):
    old = OUT/'student_01'
    # Entire base scene seeds are grouped, never split into neighboring frames.
    train = sorted((old/'xy').glob('*_xy'))+sorted((old/'dev').glob('*_*'))
    for d in sorted((root/'demos').glob('*_*')):
        if json.loads((d/'result.json').read_text())['task_success']:
            train.append(d)
    val = sorted(d for d in (old/'test').glob('*_*') if d.name.endswith(('_clean', '_combined')))
    if len(val) != 4 or len(train) < 12:
        raise ValueError('Incomplete training or validation set')
    start, coeff = supervision()
    payload = dict(start=start, coeff=coeff.astype(np.float32))
    for split, folders in [('train', train), ('valid', val)]:
        samples = [example(f, start) for f in folders]
        for name, array in zip(('x', 'hold', 'chunk', 'target'), zip(*samples), strict=True):
            payload[split+'_'+name] = np.concatenate(array)
        payload[split+'_sources'] = np.array([str(f.relative_to(OUT)) for f in folders])
        print(split, len(samples), 'decisions', len(payload[split+'_x']), 'holds', payload[split+'_hold'].sum())
    with (root/'examples.npz').open('xb') as f:
        np.savez_compressed(f, **payload)
    export_vision(root)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    prepare(p.parse_args().root)
