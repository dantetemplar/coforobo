"""Direct BC over joint-trajectory choices. No detector, object coordinates, clock or seed in the policy."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from coforobo.perception.dino_encoder import Dino, SHA256, digest
from experiments.common.cell_teacher import save


def tokens(encoder, rgb):
    # Keep patch positions, compress channels, no reference view subtraction.
    raw = encoder(rgb)
    projection = torch.randn(384, 24, generator=torch.Generator().manual_seed(3271))/np.sqrt(384)
    return (raw @ projection).flatten(1).numpy()


class Policy:
    def __init__(self, path, *, vision=True):
        with np.load(path) as data:
            if data['dino'].item() != SHA256 or data['bank'].item() != digest(path.parent/'bank.npz'):
                raise ValueError('Different motor or visual representation')
            mode = 'rgb' if vision else 'blind'
            self.mean, self.scale, self.weight, self.bias = [data[mode+'_'+k] for k in ('mean', 'scale', 'w', 'b')]
        self.encoder = Dino() if vision else None

    def logits(self, state, image=None):
        if state.shape != (266,) or not np.isfinite(state).all():
            raise ValueError('Expected hardware packet and previous targets')
        x = state
        if self.encoder:
            x = np.concatenate((state, tokens(self.encoder, image[None])[0]))
        return self.weight @ np.clip((x-self.mean)/self.scale, -5., 5.)+self.bias


def fit(root, gpu):
    with np.load(root/'train.npz') as data:
        rgb, state, seeds = data['rgb'], data['state'], data['seeds']
    groups, choices = rgb.shape[:2]
    if groups < 24 or len(set(seeds)) != groups:
        raise ValueError('Require disjoint render sets')
    encoder = Dino()
    if gpu:
        encoder.accelerate(graph=False)
    states = np.repeat(state, choices, axis=0)
    visual = np.concatenate([tokens(encoder, row) for row in rgb])
    labels = torch.arange(choices).repeat(groups)
    split, test = (groups-16)*choices, (groups-8)*choices
    results = dict(groups=groups, train=split, validation=test-split, test=len(labels)-test,
                   split_seeds=[int(seeds[0]), int(seeds[groups-16]), int(seeds[groups-8])])
    archive = dict(dino=SHA256, bank=digest(root/'bank.npz'))
    for key, x in [('blind', states), ('rgb', np.hstack((states, visual)))]:
        mean = x[:split].mean(0)
        sd = x[:split].std(0).clip(.05)
        data = torch.from_numpy(np.clip((x-mean)/sd, -5., 5.).astype('f'))
        device = 'cuda' if gpu else 'cpu'
        net = nn.Linear(x.shape[1], choices, device=device)
        nn.init.zeros_(net.weight)
        nn.init.zeros_(net.bias)
        opt = torch.optim.AdamW(net.parameters(), lr=.00025, weight_decay=.05)
        inputs, target = data[:split].to(device), labels[:split].to(device)
        for _ in range(60):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(net(inputs), target)
            loss.backward()
            opt.step()
        net.cpu().eval()
        with torch.no_grad():
            pred = net(data).argmax(1)
            hit = (pred == labels).int()
            results[key] = dict(train_correct=int(hit[:split].sum()), val_correct=int(hit[split:test].sum()),
                                test_correct=int(hit[test:].sum()), test_by_action=hit[test:].view(-1, choices).sum(0).tolist())
        archive.update({key+'_'+k: v for k, v in dict(mean=mean, scale=sd, w=net.weight.detach().numpy(),
                                                       b=net.bias.detach().numpy()).items()})
    with (root/'actor.npz').open('xb') as f:
        np.savez_compressed(f, **archive)
    save(root/'fit.json', results)
    print(results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--gpu', action='store_true')
    args = p.parse_args()
    fit(args.root, args.gpu)
