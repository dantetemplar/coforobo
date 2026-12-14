"""Optional exposure-robust action correction head, leaving stream_aug2 unchanged.

Only the original training slides are used. The initial command vector is a
noisy teacher projection at training time; the actual DINO output is used in
physical evaluation. No training on the physical test suite.
"""
import argparse
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from coforobo.perception.dino_encoder import digest
from coforobo.policies.stream_net import StreamNet
from coforobo.policies.train_stream import NIGHT, load, score


def perturb(images, code):
    n, t = images.shape[:2]
    # Most gain is coherent across time and both eyes. Some camera exposure
    # variation remains, plus the small independent per-pixel noise after pooling.
    shifted = torch.rand(n) < .7
    gain = torch.where(shifted, torch.rand(n)*.40+.80, 1.)
    gain = gain[:, None] + torch.randn(n, t) * .007
    x = images * gain[:, :, None, None, None]
    x = (x + .005*torch.randn_like(x)).clamp(0, 1)
    # Train both with the typical error and occasional bad visual memory.
    sigma = torch.where(shifted, torch.rand(n)*.16+.03, .04)
    initial = code[:, 0] + torch.randn_like(code[:, 0])*sigma[:, None]
    return x, initial


def train(name, epochs):
    if not name.startswith('stream_') or Path(name).name != name:
        raise ValueError('Use a simple stream_* name')
    output = NIGHT / (name+'.pt')
    if output.exists():
        raise FileExistsError('Refuse to replace an existing policy')
    parent = NIGHT / 'stream_aug2.pt'
    params = torch.load(parent, map_location='cpu', weights_only=True)
    if params['seeds'] != list(range(3301, 3310)):
        raise ValueError('Unexpected training split')
    torch.manual_seed(8269)
    x, q, code, moved = load(params['seeds'])
    validation = load([3310])
    model = StreamNet()
    model.load_state_dict(params['net'])
    opt = torch.optim.AdamW(model.parameters(), lr=.0004)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.000015)
    history = []
    started = time.monotonic()
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(x)).split(32):
            images, initial = perturb(x[ids], code[ids])
            encoders = q[ids] + torch.randn_like(q[ids])*.0004
            predicted, logits, _ = model(images, encoders, initial)
            motion = moved[ids]
            # False corrections risk spoiling an already accurate static grasp.
            weights = 1. + .5*(1.-motion)
            gate_loss = F.binary_cross_entropy_with_logits(logits, motion, weight=weights)
            delta = F.smooth_l1_loss(predicted, code[ids], beta=.1, reduction='none').mean(2)
            loss = (delta*(.35+motion)).mean() + .18*gate_loss
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        scheduler.step()
        if epoch == 0 or (epoch+1) % 10 == 0 or epoch+1 == epochs:
            metrics = dict(epoch=epoch+1, elapsed_s=round(time.monotonic()-started, 2),
                           clean=score(model, validation))
            history.append(metrics)
            print(metrics, flush=True)
    params.update(net=model.state_dict(), residual_parent=digest(parent), augmented_epochs=epochs)
    tmp = output.with_suffix('.partial.pt')
    torch.save(params, tmp)
    tmp.replace(output)
    output.with_suffix('.json').write_text(json.dumps(dict(parent=parent.name, epochs=epochs,
                                                           train=params['seeds'], development=3310,
                                                           history=history), indent=2, allow_nan=False))
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--name', default='stream_aug3')
    parser.add_argument('--epochs', type=int, default=40)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Expected a positive epoch count')
    torch.set_num_threads(1)
    train(args.name, args.epochs)
