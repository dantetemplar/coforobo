"""CPU PyTorch training in the locked wbc environment; export NumPy weights."""
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn

from coforobo.perception.stereo_model import CENTER, SCALE, features

OUT = Path(__file__).resolve().parents[2] / 'out'


def fit(x, target, name, params):
    split = len(x) * 7 // 8
    mean = x[:split].mean(0)
    scale = x[:split].std(0).clip(.032 if name == 'tool' else 6)
    x = (x - mean) / scale
    params.update({name+'mean': mean, name+'scale': scale,
                   name+'limit': (x[:split]**2).mean(1).max() * 2.5})
    x, y = torch.from_numpy(x), torch.tensor(target, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(x.size(1), 128), nn.Tanh(), nn.Linear(128, y.size(1)))
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 140)
    for epoch in range(140):
        for ids in torch.randperm(split).split(128):
            batch = x[ids]
            prediction = net(batch + torch.randn_like(batch)*.035)
            loss = (prediction - y[ids]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
    for i, layer in enumerate((net[0], net[2])):
        params[name+'w'+str(i)] = layer.weight.detach().numpy().T.copy()
        params[name+'b'+str(i)] = layer.bias.detach().numpy()
    return (net(x[split:]).detach() - y[split:]).numpy()


def main():
    torch.manual_seed(441)
    torch.set_num_threads(2)
    with np.load(OUT / 'policy/policy_images.npz') as data:
        patches, y = data['patches'], (data['labels'] - CENTER) / SCALE
    params, errors = {}, []
    for name, targets in [('tool', y[:, :3]), ('station', y[:, 3:])]:
        x = np.concatenate([features(a, name) for a in np.array_split(patches, 16)])
        errors.append(fit(x, targets, name, params))
    error = abs(np.hstack(errors)) * SCALE * [1000, 1000, 1, 1000, 1000]
    report = dict(train=len(y)-len(error), validation=len(error),
                  mae_mm_deg=error.mean(0).tolist(), max_mm_deg=error.max(0).tolist())
    print(report)
    (OUT / 'vision/stereo_validation.json').write_text(json.dumps(report, indent=2))
    np.savez_compressed(OUT / 'vision/stereo_net.npz', **params)


if __name__ == '__main__':
    main()
