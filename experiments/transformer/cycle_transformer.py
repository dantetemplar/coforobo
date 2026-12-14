"""One observation transformer predicting paired left/right joint changes over all held skills."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from coforobo.perception.dino_encoder import SHA256
from experiments.common.cell_teacher import save

LAGS = np.array([18, 12, 8, 5, 3, 2, 1, 0])
WINDOWS = {'fork': ('seat', 17, 24), 'button': ('push', 31, 45), 'tamp': ('press', 31, 45)}


class Whole(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(836))
        self.register_buffer('std', torch.ones(836))
        self.project = nn.Linear(836, 96)
        self.prior = nn.Linear(45, 96)
        self.relative = nn.Parameter(torch.randn(1, len(LAGS), 96)*.2)
        layer = nn.TransformerEncoderLayer(96, 4, 192, batch_first=True, norm_first=True, dropout=.05, activation='gelu')
        self.net = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(96), nn.Linear(96, 160), nn.SiLU(), nn.Linear(160, 135))

    def forward(self, history):
        z = ((history-self.mean)/self.std).clamp(-5., 5.)
        tokens = self.project(z)+self.prior(z[:, :, 663:708])+self.relative
        return self.head(self.net(tokens)[:, -1]).reshape(-1, 3, 45)*.05


def paths(root, row):
    seed = row['seed']
    if row['source'] == 'held-ik':
        return root.parent/'hold_01'/f's{seed}'
    plan = json.loads((root/'plan.json').read_text())
    live = dict(zip(plan['paired'], plan['live'], strict=True))
    live.update({key: f'extra{i}' for i, key in enumerate(plan['extra'])})
    return root/live[seed]/'episode'


def example(root, row):
    folder = paths(root, row)
    meta = json.loads((folder/'initial.json').read_text())
    with np.load((root/row['data']).with_name('probe.npz')) as w:
        if w['il'].item() != row['sha256'] or w['dino'].item() != SHA256:
            raise ValueError('Different representation')
        x = np.concatenate((w['history'], w['prior'], w['vision']), axis=1)
        # Within each rollout no token can come from the future or another episode.
        past = np.maximum(0, np.arange(len(x))[:, None]-LAGS)
        return torch.tensor(x[past], dtype=torch.float32), torch.tensor(w['delta']), w['decision_ms'], meta


def load_examples(root):
    index = json.loads((root/'index.json').read_text())
    groups = {k: [r for r in index['episodes'] if r['split'] == k] for k in ('train', 'validation')}
    if set(x['seed'] for x in groups['train']) & set(x['seed'] for x in groups['validation']):
        raise ValueError('Shared reset')
    return {k: [example(root, row) for row in rows] for k, rows in groups.items()}


def intervention(x, other, at, other_at):
    # Replace ONLY the visual history. Stage alignment for this counterfactual
    # is offline judge work, never an input channel or a target substitution.
    result = x.clone()
    ids = np.clip(np.arange(len(x))+other_at-at, 0, len(other)-1)
    result[:, :, 708:] = other[ids, :, 708:]
    return result


def train(root, dest, gpu, balance=False):
    torch.manual_seed(57332)
    torch.set_num_threads(2)
    device = 'cuda' if gpu else 'cpu'
    data = load_examples(root)
    x, y = [torch.cat([row[i] for row in data['train']]).to(device) for i in (0, 1)]
    # Extra contact supervision is confined to the training split. No stage
    # or time information goes to the model, including in the balanced run.
    important = []
    for _, _, t, info in data['train']:
        contact = np.zeros(len(t), bool)
        for name, _, _ in WINDOWS.values():
            at = info['stages'][name]
            end = min(v for v in info['stages'].values() if v > at)
            contact |= (t >= at-500) & (t < end)
        important.append(contact)
    selected = torch.tensor(np.flatnonzero(np.concatenate(important)), device=device)
    model = Whole().to(device)
    model.mean.copy_(x[:, -1].mean(0))
    model.std.copy_(x[:, -1].std(0).clamp(min=.01))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 70, eta_min=.00004)
    dest.mkdir(exist_ok=False, parents=True)
    for epoch in range(70):
        for ids in torch.randperm(len(x), device=device).split(192):
            if balance:
                ids = torch.cat([ids, selected[torch.randint(len(selected), (96,), device=device)]])
            bx = x[ids].clone()
            bx += .012*model.std*torch.randn_like(bx)
            pred = model(bx)
            loss = F.smooth_l1_loss(pred*10, y[ids]*10, beta=.025)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            opt.step()
        schedule.step()
        if (epoch+1)%10 == 0:
            print(epoch+1, float(loss.detach()), flush=True)
    model.cpu().eval()
    with (dest/'whole.pt').open('xb') as f:
        torch.save(model.state_dict(), f)
    results = []
    with torch.no_grad():
        for i, (xx, yy, t, info) in enumerate(data['validation']):
            donor = next(other for other in data['validation'] if other[3]['domain']['seed'] != info['domain']['seed'])
            row = dict(seed=info['domain']['seed'], mae_mrad=float((model(xx)-yy).abs()[:, :, 17:].mean()*1000))
            for k, (name, lo, hi) in WINDOWS.items():
                begin = info['stages'][name]
                end = min(v for v in info['stages'].values() if v > begin)
                j = np.flatnonzero((t >= begin-500) & (t+500 <= end))
                shifted = intervention(xx, donor[0], np.searchsorted(t, begin),
                                       np.searchsorted(donor[2], donor[3]['stages'][name]))
                normal, altered = model(xx[j]), model(shifted[j])
                row[k] = dict(samples=len(j), normal=float((normal-yy[j]).abs()[:, :, lo:hi].mean()*1000),
                              swapped=float((altered-yy[j]).abs()[:, :, lo:hi].mean()*1000))
            results.append(row)
    save(dest/'offline.json', dict(train=len(x), test=sum(len(item[0]) for item in data['validation']),
                                  parameters=sum(p.numel() for p in model.parameters()), results=results))
    print(results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--gpu', action='store_true')
    p.add_argument('--balance', action='store_true')
    train(**vars(p.parse_args()))
