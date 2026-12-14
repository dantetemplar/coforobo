"""Behavior cloning from demonstrations. Labels and teacher models stay offline."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiments.common.policy import OUT
from experiments.transformer.student_data import TRAIN, VALID, FOLDER
from experiments.transformer.student_net import MotorMemory, HandAction, pixels


def load_sequences(root, split, device):
    groups = []
    for i, source in enumerate(TRAIN if split == 'train' else VALID):
        with np.load(root/f'{split}_{i}.npz') as data:
            if str(data['source']) != source:
                raise ValueError('Source split changed')
            groups.append((pixels(torch.from_numpy(data['rgb'])), torch.from_numpy(data['joints']),
                           torch.from_numpy(data['codes'])))
    return [torch.cat(a).to(device) for a in zip(*groups)]


def train_visual(root, device):
    x, q, y = load_sequences(root/'data', 'train', device)
    vx, vq, vy = load_sequences(root/'data', 'valid', device)
    model = MotorMemory().to(device)
    model.fit_features(x, y)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 100, eta_min=.00008)
    print('stereo train/validation:', x.shape, vx.shape, flush=True)
    for epoch in range(100):
        for ids in torch.randperm(len(x)).split(64):
            frames = x[ids]
            commands, _ = model(frames + torch.randn_like(frames)*.5, q[ids]+torch.randn_like(q[ids])*.003)
            # The first upright image cannot observe the worktop. No gate/phase labels.
            loss = F.smooth_l1_loss(commands[:, 1:], y[ids, 1:], beta=.12)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
        scheduler.step()
        if (epoch+1) % 20 == 0:
            with torch.no_grad():
                pred, gain = model(vx, vq)
                err = (pred-vy).abs()[:, 1:]
                report = dict(train=len(x), validation=len(vx), steps=x.size(1),
                              mae=float(err.mean()), by_observation=err.mean((0, 2)).tolist(),
                              mean_write=gain.mean(0).tolist(), static_memory_mae=float((vy[:, 1:]-vy[:, 1:2]).abs().mean()))
                print(epoch+1, report['mae'], np.round(report['by_observation'], 3), flush=True)
                print('gain', gain.mean(0).cpu().numpy().round(2), flush=True)
    return model, report


def hand_examples(sources):
    x, y = [], []
    for source in sources:
        with np.load(source/'telemetry.npz') as data, np.load(source/'world.npz') as w:
            if bool(w['interrupted']):
                raise ValueError(f'Incomplete demonstration: {source}')
            requested = data['desired']
            measured = data['q']
            touch = data['touch']
            # Label a sustained command from the demonstrated motor sequence,
            # not from a sensor threshold. Exclude terminal stationary padding.
            same = (np.ptp(requested.reshape(-1, 100, 45), axis=1) == 0).all(1)
            last_motion = np.flatnonzero(~same)[-1]
            for k in range(1, last_motion+1):
                t = 100*k
                prev = requested[t-1, 24:31]
                x.append(np.r_[prev, measured[t, 31:38]-prev, touch[t-40:t, 0].mean(0)])
                y.append(int(same[k]))
    return torch.tensor(np.asarray(x), dtype=torch.float32), torch.tensor(y)


def train_hands(root, device):
    # Keep unsuccessful demonstrations on disk, never imitate them.
    demos = [root/'hands'/f'demo_{i}' for i in range(6)]
    success = [bool(json.loads((p/'result.json').read_text())['task_success']) for p in demos]
    train = [OUT/name for name in TRAIN]+[p for p, ok in zip(demos[:4], success[:4], strict=True) if ok]
    val = [OUT/name for name in VALID]+[p for p, ok in zip(demos[4:], success[4:], strict=True) if ok]
    x, y = hand_examples(train)
    vx, vy = hand_examples(val)
    model = HandAction()
    model.mean.copy_(x.mean(0))
    model.scale.copy_(x.std(0).clamp_min(.005))
    model.scale[14:].clamp_min_(.25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004)
    weight = torch.tensor([1., float((y == 0).sum()/y.sum())])
    for _ in range(350):
        noisy = x+.02*model.scale*torch.randn_like(x)
        loss = F.cross_entropy(model(noisy), y, weight=weight)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predictions = model(vx).argmax(-1)
        report = dict(successful_demos=success, train=len(x), holds=int(y.sum()), validation=len(vx), validation_holds=int(vy.sum()),
                      false_wait=int(((predictions == 1) & (vy == 0)).sum()),
                      false_go=int(((predictions == 0) & (vy == 1)).sum()))
    print(report)
    return model, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('head', choices=('visual', 'hand'))
    parser.add_argument('--root', type=Path, default=FOLDER)
    parser.add_argument('--name')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    torch.manual_seed(50912)
    torch.set_num_threads(2)
    path = args.root/(args.name or args.head)
    if path.with_suffix('.pt').exists():
        raise FileExistsError(path)
    fn = train_visual if args.head == 'visual' else train_hands
    model, report = fn(args.root, args.device)
    report['parameters'] = sum(p.numel() for p in model.parameters())
    with path.with_suffix('.pt').open('xb') as f:
        torch.save(dict(model=model.cpu().state_dict(), head=args.head, seed=50912), f)
    with path.with_suffix('.json').open('x') as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
