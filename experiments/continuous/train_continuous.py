"""Causal joint sequence encoder and continuous stereo-conditioned action head."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.perception.dino_encoder import digest
from experiments.transformer.attn_net import ActionTransformer, LAGS, features
from experiments.common.cell_teacher import save
from experiments.continuous.stream_sight import DIM
from experiments.transformer.train_attn import motor_targets

STRIDE = 3  # 100 ms observations; predict 300 ms of action in 10 ms knots
STEPS = 63


def regression(root):
    with np.load(root/'sight.npz') as data:
        arms = np.concatenate((data['center'][None], data['components']))
    chunks = [np.load(p)['goals'] for p in sorted((root/'ik').glob('*.npz'))]
    goals = np.concatenate(chunks)
    n = len(goals)-len(chunks[-1])
    start = goals[0, 0].copy()
    coeff = np.zeros((DIM+1, 615, 14), dtype=float)
    coeff[:, :, :7] = arms
    coeff[0, :, 7:] = goals[0, :, 24:31]
    coeff[0] -= start[17:31]
    at = np.arange(0, STEPS*10, STRIDE*10)[:, None]+np.arange(STRIDE*10+1)
    curves = coeff[:, at.clip(max=614)].transpose(1, 0, 2, 3)
    # Angular readout uses an orthogonal code of the supervised spline coefficients.
    # No nearest-neighbour query or class/trajectory slots in the deployed model.
    signs, weight, mean = motor_targets(curves)
    error = np.max(abs(signs@weight+mean-curves.reshape(len(signs), -1)))
    if error > 2e-6:
        raise ValueError(f'Angular head lost precision: {error}')
    return start, goals, n, signs, weight, mean


def histories(root, goals):
    # Up to 3 s of past signals. Approximate the robot channels for offline
    # plans using measured tracking errors, tau, pressure and IMU traces from
    # prior lifts. These are augmented inputs, NOT additional physical successes.
    at = (np.arange(STEPS)*10).clip(max=614)
    y = goals[:, at].astype(float)
    dy = np.gradient(goals.astype(float), .01, axis=1)[:, at]
    predicted = np.load(root/'latent.npz')['predicted']
    codes = predicted[:, :3, :6].mean(1)
    rows = np.zeros((len(goals), STEPS, 279), dtype='f')
    for i, trial in enumerate((0, 1, 4, 5)):
        with np.load(root.parent/'paired_01'/f'full{trial}'/'telemetry.npz') as src:
            j = 600+np.arange(STEPS)*100-3
            q, dq, tau, imu, touch, previous = [src[k][j] for k in ('q','dq','tau','imu','touch','desired')]
        for k in range(i, len(goals), 4):
            joints = q.copy()
            joints[:, 15:22] += y[k, :, 17:24]-previous[:, 17:24]
            rates = dq.copy()
            rates[:, 15:22] = dy[k, :, 17:24]
            visual = np.broadcast_to(codes[k], (STEPS, 6)).copy()
            visual[0] = 0.
            rows[k] = features(joints, rates, tau, imu, touch, y[k], visual)
    return rows


def aggregate(folders):
    """Correct the next-action supervisor on the learner's own visited histories.

    Rollouts preserve the original 300 ms cadence up to the refusal. Only
    existing states are relabelled; a missing post-failure frame is not invented.
    """
    import json
    import mujoco as mj
    from experiments.common.press_cell import Station
    from experiments.common.dex3 import Dex3Skin
    from experiments.common.proprio import SensorBus
    records = []
    for folder in folders:
        info = json.loads((folder/'initial.json').read_text())
        if info['push'] or info['blind'] or info['donor'] or info['reflex']:
            raise ValueError('Expected clean learner roll-in')
        cfg = Station.from_record(info['domain'])
        m, _ = cfg.build()
        d = mj.MjData(m)
        sensor, skin = SensorBus(m), Dex3Skin(m)
        with np.load(folder/'world.npz') as src:
            q, v, u, goals, codes = [src[k] for k in ('qpos', 'qvel', 'ctrl', 'desired', 'embedding')]
        history = []
        for k, end in enumerate(range(600, len(u)+1, 100)):
            cutoff = end-cfg.lag_ms
            cells = []
            for i in range(cutoff-40, cutoff+1):
                d.qpos[:], d.qvel[:], d.ctrl[:] = q[i], v[i], u[i]
                mj.mj_forward(m, d)
                p = sensor.read(d.sensordata)
                sensor.latch(d.sensordata, skin.sample(d))
                cells.append(p.touch)
            visual = codes[k-1,:6] if k else np.zeros(6)
            history.append(features(p.q[None], p.dq[None], p.tau[None], p.imu[None],
                                    np.mean(cells[-40:], axis=0)[None], goals[end-1:end], visual[None])[0])
            if k % STRIDE == 0 and k < STEPS:
                records.append((np.stack([history[max(0, k-lag)] for lag in LAGS]), k//STRIDE))
    return records


def train(root, dest, gpu, epochs, rollins=(), visible=9):
    torch.manual_seed(5197)
    torch.set_num_threads(2)
    dest.mkdir(exist_ok=False, parents=True)
    device = 'cuda' if gpu else 'cpu'
    start, goals, n, signs, weight, bias = regression(root)
    samples = torch.tensor(histories(root, goals), device=device)
    net = ActionTransformer().to(device)
    net.calibrate(samples[:n].flatten(0, 1))
    corrections = aggregate(rollins)
    if corrections:
        cx, cy = zip(*corrections)
        cx = torch.tensor(np.stack(cx), device=device)
        cy = torch.tensor(cy, device=device)
        net.scale[:221] *= 5.
        net.scale[-7:] *= 5.
    codes = torch.tensor(signs, device=device, dtype=torch.float32)
    lags = torch.tensor(LAGS, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=.0016)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00008)
    count = len(codes)
    for epoch in range(epochs):
        net.train()
        for idx in torch.randperm(n*count, device=device).split(256):
            key = idx % count
            chosen = idx//count
            at = key*STRIDE
            x = samples[chosen[:, None], (at[:, None]-lags).clip(min=0)]
            if corrections:
                subset = torch.randint(len(cy), (48,), device=device)
                x = torch.cat([x, cx[subset]])
                key = torch.cat([key, cy[subset]])
                at = key*STRIDE
            z = torch.randn_like(x)*.035+torch.randn_like(x[:, :1])*.06
            x = x+z*net.scale
            # Sporadically drop individual dynamic cues, including contact.
            x[:, :, :221] = torch.where(torch.rand(len(x), 1, 1, device=device)<.22,
                                        net.mean[:221], x[:, :, :221])
            x[:, :, 266:272] += torch.randn_like(x[:, :, 266:272])*.28
            latent, update = net(x)
            # Offline supervisory mask for camera occlusion. No time, mask,
            # task phase or teacher signal is ever supplied to the actor.
            target = (at <= visible).float()
            loss = F.softplus(-latent*codes[key]).mean()+.06*F.binary_cross_entropy_with_logits(update, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        schedule.step()
        if (epoch+1) % 10 == 0 or epoch == epochs-1:
            net.eval()
            with torch.no_grad():
                k = torch.arange(count, device=device).repeat(len(samples)-n)
                x = samples[n:][:, (torch.arange(count, device=device)[:, None]*STRIDE-lags).clip(min=0)]
                h, u = net(x.flatten(0, 1))
                wrong = int((h.sign() != codes[k]).any(1).sum())
                err = float(((h.tanh()-codes[k])@torch.tensor(weight, device=device)).abs().max())
                misses = int(((u > 0) != (k*STRIDE <= visible)).sum())
                print(epoch+1, float(loss.detach()), wrong, err, misses, flush=True)
    with (dest/'actor.pt').open('xb') as f:
        torch.save(dict(net=net.cpu().state_dict(), weight=torch.tensor(weight), bias=torch.tensor(bias),
                        start=torch.tensor(start), sight=digest(root/'sight.npz'), bounded=bool(corrections)), f)
    save(dest/'fit.json', dict(train_plans=n, validation_plans=len(goals)-n, epochs=epochs, visible=visible,
                               rollins=[str(p) for p in rollins], corrective_queries=len(corrections),
                               parameters=sum(p.numel() for p in net.parameters()), angular_parameters=int(weight.size),
                               wrong_sign_queries=wrong, validation_queries=len(k), max_coeff_error=err, gate_misses=misses))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--gpu', action='store_true')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--rollins', type=Path, nargs='+', default=[])
    parser.add_argument('--visible', type=int, default=9)
    args = parser.parse_args()
    train(**vars(args))
