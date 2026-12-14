"""Publish only reviewed physical held-grip examples; keep exclusions and provenance."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.common.audit_cell import digest
from experiments.common.cell_data import Episode
from experiments.common.cell_teacher import save
from experiments.spatial.spatial_review import inspect


def geometry(report, clearance):
    reasons = []
    if clearance['intersections'] or not 1 <= clearance['stride_ms'] <= 100:
        reasons.append('Equipment or tool mesh clearance')
    for side in ('left', 'right'):
        shell = report.get(side)
        if not shell or shell['count'] < 1:
            reasons.append(f'{side} missing contacts')
        elif shell['max_gap_mm'] > .25 or shell['max_inside_mm'] > .5:
            reasons.append(f'{side} visible gap or overlap outside 0.25/0.50 mm')
    return reasons


def summarize(entries):
    return dict(episodes=len(entries), **{k: sum(row[k] for row in entries)
                                         for k in ('samples', 'stereo', 'decisions', 'bytes')})


def catalog(root):
    plan = json.loads((root/'plan.json').read_text())
    entries, rejected = [], []
    jobs = [('base', seed, root.parent/'hold_01'/f's{seed}') for seed in plan['paired']]
    jobs += [('live', seed, root/name/'episode') for name, seed in zip(plan['live'], plan['paired'], strict=True)]
    jobs += [('live', seed, root/f'extra{i}'/'episode') for i, seed in enumerate(plan['extra'])]
    for kind, seed, folder in jobs:
        meta, row = inspect(folder, live=kind == 'live')
        if not row['success']:
            rejected.append(row)
            continue
        cache = root/kind/str(seed)
        audit = json.loads((cache/'audit.json').read_text())
        ready = json.loads((cache/'il/ready.json').read_text())
        if not (meta['domain']['seed'] == ready['seed'] == seed and not ready['stress'] and
                ready['samples'] == row['samples'] == audit['steps'] and audit['success'] and
                ready['source'] == audit['operator']['source'] == row.get('source', 'held-ik') and
                max(audit['max_errors'].values()) < 1e-8 and ready['audit'] == digest(cache/'audit.json')):
            raise ValueError(f'Bad replay: {cache}')
        for k in ('initial.json', 'result.json', 'telemetry.npz', 'world.npz'):
            if digest(folder/k) != audit['inputs'][k]:
                raise ValueError('Episode changed: '+str(folder))
        shell = json.loads((folder/'shell.json').read_text())
        clearance = json.loads((folder/'clearance.json').read_text())
        tags = geometry(shell, clearance)
        if clearance['samples'] != len(range(0, row['samples'], clearance['stride_ms'])):
            raise ValueError('Incomplete mesh audit')
        data = cache/'il/data.npz'
        if ready['sha256'] != digest(data) or ready['codec'] != 'JPEG Q96 4:4:4':
            raise ValueError('Invalid data cache')
        ds = Episode(data)
        if not (len(ds) == ready['decisions'] and len(ds.offset)-1 == ready['stereo'] and
                len(ds.desired) == ready['samples']):
            raise ValueError('Window alignment')
        for i in [0, len(ds)//2, len(ds)-1]:
            x, y, mask = ds.sample(i)
            t = ds.decisions[i]
            if set(x) != {'sensors', 'previous', 'rgb'} or x['sensors'].shape != (10, 221):
                raise ValueError('Unexpected student channel')
            np.testing.assert_array_equal(x['previous'], ds.desired[t-1])
            np.testing.assert_array_equal(y[mask], ds.desired[t:t+600:20])
        row.update(source=ready['source'], data=str(data.relative_to(root)), sha256=ready['sha256'],
                   bytes=data.stat().st_size, stereo=ready['stereo'], decisions=ready['decisions'],
                   split='validation' if seed in (plan['paired'][-1], plan['extra'][-1]) else 'train',
                   exercise=seed in plan['extra'], max_replay_error=max(audit['max_errors'].values()),
                   surfaces={s: shell[s] for s in ('left', 'right')})
        if tags:
            row.update(split='excluded', reasons=tags)
            rejected.append(row)
        else:
            entries.append(row)
    splits = {key: [r for r in entries if r['split'] == key] for key in ('train', 'validation')}
    if {r['seed'] for r in splits['train']} & {r['seed'] for r in splits['validation']}:
        raise ValueError('Repeated scene across splits')
    return dict(totals=summarize(entries), astra=summarize([r for r in entries if r['source']=='astra-live']),
                splits={k: summarize(v) for k, v in splits.items()}, episodes=entries, excluded=rejected)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('--check', action='store_true')
    args = p.parse_args()
    result = catalog(args.root)
    target = args.root/'index.json'
    if args.check:
        if json.loads(target.read_text()) != result:
            raise ValueError('Index changed')
    else:
        save(target, result)
    print(result['totals'], result['astra'], result['splits'])
    print('Excluded:', [(r['seed'], r.get('reasons', r['failure'])) for r in result['excluded']])
