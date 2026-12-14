"""Train recurrent stereo action corrections from non-overlapping physical slide tracks."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from coforobo.perception.dino_encoder import OUT
from coforobo.policies.stream_net import StreamNet, preprocess

NIGHT = OUT / 'night'


def load(seeds):
    groups = []
    for seed in seeds:
        with np.load(NIGHT / f'tracks_{seed}.npz') as data:
            x = preprocess(torch.from_numpy(data['frames']))
            tensors = [torch.as_tensor(data[k], dtype=torch.float32)
                       for k in ('encoders', 'codes', 'moved')]
            groups.append((x, *tensors))
    return [torch.cat(a, dim=0) for a in zip(*groups)]


@torch.no_grad()
def score(model, validation):
    model.eval()
    x, q, code, moved = validation
    predictions, logits, _ = model(x, q, code[:, 0])
    # Compare latest estimates while the hand is still able to move safely.
    raw = logits.sigmoid()
    vote = (raw[:, 1:] > .8) & (raw[:, :-1] > .8)
    frames = slice(18, 24)
    active = moved[:, -1].bool()
    motion = vote[:, :23].any(1)
    correction = (predictions[:, frames] - code[:, frames]).abs().mean((1, 2))
    base = (code[:, :1] - code[:, frames]).abs().mean((1, 2))
    return dict(moving=int(active.sum()), stationary=int((~active).sum()),
                true_positive=int((motion & active).sum()), false_positive=int((motion & ~active).sum()),
                base_error=float(base[active].mean()), code_error=float(correction[active].mean()))


def train(name, seeds, val_seed, epochs):
    if val_seed in seeds or not seeds:
        raise ValueError('Validation must be a separate recording shard')
    if Path(name).name != name or not name.startswith('stream_'):
        raise ValueError('Choose a simple stream_* name')
    path = NIGHT / (name + '.pt')
    if path.exists():
        raise FileExistsError('Refuse to replace a published checkpoint; use another version name')
    torch.manual_seed(2612)
    x, q, code, moved = load(seeds)
    validation = load([val_seed])
    model = StreamNet()
    model.mean.copy_(q.mean((0, 1)))
    model.scale.copy_(q.std((0, 1)).clamp_min(.002))
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=.00008)
    history = []
    t0 = time.monotonic()
    for epoch in range(epochs):
        model.train()
        for ids in torch.randperm(len(x)).split(32):
            initial = code[ids, 0] + torch.randn_like(code[ids, 0])*.055
            image = x[ids]
            image = image + torch.randn_like(image)*.006
            joints = q[ids] + torch.randn_like(q[ids])*.0004
            pred, logits, _ = model(image, joints, initial)
            delta = F.smooth_l1_loss(pred, code[ids], beta=.1, reduction='none').mean(2)
            motion = F.binary_cross_entropy_with_logits(logits, moved[ids])
            loss = (delta*(.35 + moved[ids])).mean() + .10*motion
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        schedule.step()
        if (epoch+1) % 10 == 0 or epoch == 0 or epoch+1 == epochs:
            report = dict(epoch=epoch+1, wall_s=round(time.monotonic()-t0, 1), **score(model, validation))
            print(name, report, flush=True)
            history.append(report)
    temporary = path.with_suffix('.partial.pt')
    torch.save(dict(net=model.state_dict(), seeds=seeds, validation=val_seed, epochs=epochs), temporary)
    temporary.replace(path)
    path.with_suffix('.json').write_text(json.dumps(dict(train=seeds, validation=val_seed,
                                                        samples=len(x), history=history), indent=2))
    print(path, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', default='stream_v1')
    p.add_argument('--first', type=int, default=3301)
    p.add_argument('--last', type=int, default=3309)
    p.add_argument('--validation', type=int, default=3310)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    train(args.name, list(range(args.first, args.last+1)), args.validation, args.epochs)
