"""Distill future joint curves into a sensor transformer, then fit a dense angular readout."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.transformer.attn_data import ROOT
from experiments.transformer.attn_net import ActionTransformer, HIDDEN


def motor_targets(coeff):
    """Distributed motor supervision: signs of projections of whitened future actions.

    Similar trajectories have correlated targets. The projection is an offline
    training aid. No template, time index or nearest-neighbour search is exported.
    """
    y = coeff.reshape(len(coeff), -1).astype(float)
    center = y.mean(0)
    values, axes = np.linalg.eigh((y-center)@(y-center).T)
    sketch = axes * np.sqrt(values.clip(0.)/(values.clip(0.)+1e-6))
    directions = np.random.default_rng(86471).standard_normal((len(sketch), HIDDEN))
    signatures = np.sign(sketch @ directions)
    projection = np.linalg.pinv(signatures, rcond=1e-6)
    readout = projection @ (y-center)
    return signatures, readout.astype('f'), center.astype('f')


def tensors(data, split, device):
    return [torch.from_numpy(data[split+'_'+name]).to(device) for name in ('x', 'hold', 'chunk')]


@torch.no_grad()
def evaluate(net, data, codes, weight):
    x, stop, index = data
    net.eval()
    latent, wait = net(x)
    diff = wait.gt(0) != stop
    selected = index >= 0
    logits = latent[selected]
    target = codes[index[selected]]
    prediction = logits.tanh()
    stats = dict(decisions=len(index), holds=int(stop.sum()), false_wait=int((diff & ~stop).sum()),
                 false_go=int((diff & stop).sum()), chunks=len(prediction),
                 sign_errors=int((logits.sign() != target).any(1).sum()))
    if weight is not None:
        # Compute deviations in radians on all joints and future knots at
        # the nominal (zero-PC) visual context, not an actual closed-loop test.
        residual = ((prediction-target) @ weight[:, :61*45]).abs()
        stats.update(nominal_readout_mae=float(residual.mean()), nominal_readout_peak=float(residual.max()))
    return stats


def angular_metric(weight, device):
    # The Gram matrix evaluates the full spline coefficient loss without
    # allocating 160 x 44 x 61 x 45 predictions for every batch. Each motor
    # curve is integrated over a unit-covariance visual feature distribution.
    gram = weight @ weight.T / (61*45)
    return gram.to(device)


def train(root, dest, device, epochs, robust=False):
    torch.manual_seed(8435)
    torch.set_num_threads(3)
    dest.mkdir(parents=True, exist_ok=False)
    with np.load(root/'examples.npz') as data:
        training, validation = [tensors(data, split, device) for split in ('train', 'valid')]
        if set(data['train_sources']) & set(data['valid_sources']):
            raise ValueError('Shared demonstration sources')
        start = torch.from_numpy(data['start'])
        coeff = data['coeff']
    raw, weight, mean = motor_targets(coeff)
    codes = torch.tensor(raw, dtype=torch.float32, device=device)
    weight, mean = torch.from_numpy(weight), torch.from_numpy(mean)
    metric = angular_metric(weight, device) if robust else None
    x, held, index = training
    net = ActionTransformer().to(device)
    net.calibrate(x[:, -1])
    opt = torch.optim.AdamW(net.parameters(), lr=.0012)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00008)
    motion = torch.where(index >= 0)[0]
    sustain = torch.where(held)[0]
    print('train decisions', len(x), 'motion queries', len(motion), 'sustain', len(sustain), flush=True)
    for epoch in range(epochs):
        net.train()
        for ids in motion[torch.randperm(len(motion))].split(160):
            neg = torch.randint(len(x), (200,), device=device)
            pos = sustain[torch.randint(len(sustain), (24,), device=device)]
            batch = torch.cat((ids, neg, pos))
            samples = x[batch]
            # Noise on all sensor/history tokens for feedback robustness.
            samples = samples + .015*net.scale*torch.randn_like(samples)
            if robust:
                # Coherent sensor bias + sporadic stale sensor groups. Do not
                # perturb the user's reference trajectory or the physics.
                bias = .08*torch.randn_like(samples[:, :1])*net.scale
                samples = samples+bias
                mask = torch.rand(len(samples), 1, 1, device=device) < .15
                samples[:, :, :155] = torch.where(mask, net.mean[:155], samples[:, :, :155])
            logits, wait = net(samples)
            prediction, target = logits[:len(ids)], codes[index[ids]]
            motor = F.softplus(-prediction*target).mean()
            if robust:
                diff = prediction.tanh()-target
                mse = ((diff @ metric)*diff).sum(1).clamp_min(0.)
                motor = motor + .015*torch.log1p(1e6*mse).mean()
            brake = F.binary_cross_entropy_with_logits(wait, held[batch].float())
            loss = motor+.12*brake
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        schedule.step()
        if (epoch+1) % 40 == 0 or epoch+1 == epochs:
            stats = evaluate(net, validation, codes, weight.to(device))
            print(epoch+1, round(float(loss.detach()), 6), stats, flush=True)
    report = dict(train=evaluate(net, training, codes, None), validation=stats,
                  epochs=epochs, robust=robust, parameters=sum(p.numel() for p in net.parameters()),
                  dense_readout=int(weight.numel()+mean.numel()))
    with (dest/'actor.pt').open('xb') as f:
        torch.save(dict(net=net.cpu().state_dict(), weight=weight, bias=mean, start=start, join=robust), f)
    with (dest/'metrics.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--name', default='v2')
    p.add_argument('--epochs', type=int, default=240)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--robust', action='store_true')
    args = p.parse_args()
    train(args.root, args.root/args.name, args.device, args.epochs, args.robust)
