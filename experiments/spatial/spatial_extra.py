"""Exploratory test on a new off-axis approach. Does extra data help to imitate corrections?"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.common.cell_teacher import save
from experiments.spatial.spatial_probe import load, fit, STARTS, evaluate


def run(root, index):
    plan = json.loads((root/'plan.json').read_text())
    live = dict(zip(plan['paired'], plan['live'], strict=True))
    live.update({s: f'extra{i}' for i, s in enumerate(plan['extra'])})
    train, extra, test = [], [], []
    for r in index['episodes']:
        seed = r['seed']
        if r['split'] == 'validation' and not r['exercise']:
            continue
        folder = (root.parent/'hold_01'/f's{seed}' if r['source'] == 'held-ik' else root/live[seed]/'episode')
        cache = (root/r['data']).parent
        record = load(cache, folder)
        if r['split'] == 'validation':
            test.append((record, folder, cache))
        elif r['exercise']:
            extra.append(record)
        else:
            train.append(record)
    if len(test) != 1 or not extra:
        raise ValueError('No independent exercise example')
    (x, y, selected), folder, cache = test[0]
    info = json.loads((folder/'initial.json').read_text())
    with np.load(cache/'probe.npz') as data:
        ticks = data['decision_ms']
    masks = {}
    for move in info['operator']['actions']:
        action = move['action']
        if action['tool'] != 'trim':
            continue
        key = action['state'].split(':')[-1]
        side = slice(0, 7) if key == 'pickup' else slice(14, 21)
        # Only the 100 ms label within an actual operator adjustment.
        valid = (ticks >= move['start']) & (ticks+100 < move['end'])
        masks[key] = (masks.get(key, (False, None))[0] | valid, side)

    def score(predict):
        err = 1000.*(predict(x)-y).abs().numpy()
        by_key = {k: err[mask, 0, arm] for k, (mask, arm) in masks.items()}
        corrections = np.concatenate(list(by_key.values()))
        return dict(**evaluate((x, y, selected), predict), correction_windows=len(corrections),
                    correction_100ms_mrad=float(corrections.mean()),
                    correction_by_step_mrad={k: float(v.mean()) for k, v in by_key.items()})

    torch.set_num_threads(1)
    models = dict(before=train, after=train+extra)
    rows = {k: [score(fit(records, seed)) for seed in STARTS] for k, records in models.items()}
    return dict(test=info['domain']['seed'], train={k: len(v) for k, v in models.items()},
                repeat_previous=score(lambda a: torch.zeros_like(y)), scores=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    result = run(args.root, json.loads((args.root/'index.json').read_text()))
    save(args.root/'exercise_probe.json', result)
    print(result)
