"""Matched reset, out-of-fold imitation test. Offline prediction only, never robot success."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from coforobo.perception.dino_encoder import SHA256
from experiments.common.audit_cell import digest
from experiments.common.cell_teacher import save

ARMS = {'align': (0, 7), 'approach_tamper': (14, 21), 'carry': (14, 21)}
UPDATES = 600
STARTS = (417, 943)


def load(cache, folder):
    info = json.loads((folder/'initial.json').read_text())
    audit = json.loads((cache.parent/'audit.json').read_text())
    ready = json.loads((cache/'ready.json').read_text())
    if (audit['inputs']['initial.json'] != digest(folder/'initial.json') or not audit['success'] or
            ready['audit'] != digest(cache.parent/'audit.json') or ready['seed'] != info['domain']['seed']):
        raise ValueError('Audit or reset changed')
    with np.load(cache/'probe.npz') as data:
        if data['dino'].item() != SHA256 or data['il'].item() != ready['sha256']:
            raise ValueError('Features are not from this cache')
        # Only model-facing variables. Decision timestamps below select evaluation subsets only.
        features = np.concatenate([data['history'], data['prior'], data['vision']], axis=1)
        target = data['delta'][:, :, 17:45]
        times = data['decision_ms']
    keys = sorted(info['stages'], key=info['stages'].get)
    selected = {}
    for key in ARMS:
        begin = info['stages'][key]
        end = info['stages'][keys[keys.index(key)+1]]
        # All three prediction horizons must be in the actual edited block.
        selected[key] = (times >= begin) & (times+500 < end)
        if not selected[key].any():
            raise ValueError('No complete evaluation windows: '+key)
    if features.shape != (len(times), 836) or target.shape != (len(times), 3, 28):
        raise ValueError('Unexpected student schema')
    return torch.from_numpy(features), torch.from_numpy(target), selected


def fit(records, seed, vision=True):
    torch.manual_seed(seed)
    x, y = [torch.cat([row[i] for row in records]) for i in range(2)]
    mu, sd = x.mean(0), x.std(0).clamp(min=.002)
    if not vision:
        sd[-128:] = torch.inf
    x = ((x-mu)/sd).clamp(-5, 5)
    model = nn.Sequential(nn.Linear(x.shape[1], 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 84))
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.003)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, UPDATES, eta_min=.0001)
    for _ in range(UPDATES):
        # Same number of samples and updates for every arm of the comparison.
        index = torch.randint(len(x), (96,))
        pred = model(x[index]).reshape(-1, 3, 28)
        loss = nn.functional.smooth_l1_loss(pred, y[index]*10., beta=.10)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()

    @torch.no_grad()
    def predict(test):
        return model(((test-mu)/sd).clamp(-5, 5)).reshape(-1, 3, 28)/10.
    return predict


def evaluate(record, predict):
    x, y, selected = record
    errors = 1000.*(predict(x)-y).abs().numpy()
    windows = {key: errors[selected[key], :, lo:hi] for key, (lo, hi) in ARMS.items()}
    active = np.concatenate(list(windows.values()))
    return dict(edited_mrad=float(active.mean()), full_mrad=float(errors.mean()),
                by_horizon_mrad=active.mean((0, 2)).tolist(),
                **{key: float(window.mean()) for key, window in windows.items()})


def groups(pairs, held):
    # Exclude both teachers and every window from this reset, not just a random frame split.
    train = {k: [r for s, r in series.items() if s != held] for k, series in pairs.items()}
    combined = train['base']+train['live']
    return dict(**train, mixed=combined, mixed_no_rgb=combined)


def budget(cases, held, flip):
    """Exploratory controls: 3 scenes per fold; match demonstrations or window count."""
    single, half = [], []
    for i, seed in enumerate(s for s in cases['base'] if s != held):
        base, live = (cases[k][seed] for k in ('base', 'live'))
        single.append((base, live)[(i+flip) % 2])
        # Exactly as many unique windows as base; take interleaved rows, not duplicates.
        for j, (x, y, _) in enumerate((base, live)):
            count = len(base[0])//2+int(j == flip and len(base[0]) % 2)
            ids = ((np.arange(count)+(.25 if j == flip else .75))*len(x)/count).astype(int)
            if len(np.unique(ids)) != count:
                raise ValueError('Duplicate budget windows')
            half.append((x[ids], y[ids], {}))
    return dict(one_per_scene=single, equal_windows=half)


def run(root, output, controls=False):
    plan = json.loads((root/'plan.json').read_text())
    cases = {k: {} for k in ('base', 'live')}
    for seed, tag in zip(plan['paired'], plan['live'], strict=True):
        paths = dict(base=root.parent/'hold_01'/f's{seed}', live=root/tag/'episode')
        domains = [json.loads((p/'initial.json').read_text())['domain'] for p in paths.values()]
        if domains[0] != domains[1]:
            raise ValueError('Mismatched paired reset')
        for k, path in paths.items():
            cases[k][seed] = load(root/k/str(seed)/'il', path)
    torch.set_num_threads(1)
    raw = []
    for held in plan['paired']:
        for flip in range(2 if controls else 1):
            train_sets = budget(cases, held, flip) if controls else groups(cases, held)
            for key, train in train_sets.items():
                for start in STARTS:
                    predict = fit(train, start, vision=key != 'mixed_no_rgb')
                    for reference, series in cases.items():
                        raw.append(dict(reset=held, start=start, train=key, reference=reference,
                                        flip=flip, windows=sum(len(row[0]) for row in train),
                                        **evaluate(series[held], predict)))
        print('held', held, flush=True)
    summary = {}
    for key in sorted({r['train'] for r in raw}):
        summary[key] = {}
        for ref in ('base', 'live', 'both'):
            rows = [r for r in raw if r['train'] == key and ref in ('both', r['reference'])]
            summary[key][ref] = {k: np.mean([r[k] for r in rows], axis=0).tolist() for k in
                                 ('edited_mrad', 'full_mrad', 'by_horizon_mrad', *ARMS)}
    save(output, dict(metric='offline joint delta MAE in mrad; no closed-loop student control',
                      updates=UPDATES, batch_size=96, starts=STARTS, summary=summary, folds=raw))
    for key, value in summary.items():
        print(key, value['both'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--controls', action='store_true')
    args = p.parse_args()
    run(args.root, args.output, args.controls)
