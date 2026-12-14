"""Read-only validation of the tactile experiment (native pairs and Warp scene)."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from experiments.feedback import tactile_trial
from experiments.common.policy import EARLY, OUT, REFERENCE
from experiments.feedback.warp import assess


def tactile_evidence(path):
    with np.load(path, allow_pickle=False) as hand:
        cells, requests = hand['cells_N'], hand['requests']
    if np.any(cells[0]) or len(cells) != len(requests):
        raise ValueError('Bad initial pressure or missing control sample')
    extra = EARLY.cap_mm * (requests[:, 1] - requests[:, 0])
    indices = np.flatnonzero(extra > 1e-8)
    if not len(indices) or extra.min() < 0 or extra.max() > .35 + 1e-9:
        raise ValueError('Missing or unbounded tactile contribution')
    active = [np.flatnonzero(x.max(0)).tolist() for x in cells.transpose(1, 0, 2)]
    right = np.flatnonzero(cells[:, 1, 14:21].sum(axis=1) > 0)
    return dict(active=active, first_update_ms=int(indices[0]), update_steps=len(indices),
                extra_mm=float(extra.max()), right_index_first_ms=int(right[0]) if right.size else None)


def native(folder):
    tactile_trial.verify(folder)
    rows = {}
    for i, suite, enabled, stem in tactile_trial.cases():
        row = json.loads((folder/(stem+'.json')).read_text())
        rows[i, suite, enabled] = row
    table = []
    for (i, suite, enabled), row in rows.items():
        if not enabled:
            continue
        baseline = rows[i, suite, False]
        if (row['scene'], row['push']) != (baseline['scene'], baseline['push']):
            raise ValueError('Mismatched tactile pair')
        pair = dict(index=i, suite=suite, control_ok=baseline['dual'], touch_ok=row['dual'])
        if 'failure' not in row and 'failure' not in baseline:
            a, b = [item['loads']['fork']['vector_20ms_peak_N'] for item in (baseline, row)]
            pair.update(control_N=a, touch_N=b, change_N=b-a)
        table.append(pair)
    return table


def warp(folder):
    from coforobo.night.warp_series import cases
    job = json.loads((folder/'condition.json').read_text())
    expected = next(cases(job['seed'], 1))
    if not all(job[k] == value for k, value in expected.items()):
        raise ValueError('Cannot regenerate Warp conditions')
    result = {}
    for name in ('observer', 'early', 'touch'):
        gains = REFERENCE if name == 'observer' else EARLY
        result[name] = assess(job, folder/(name+'.npz'), gains, touch=name == 'touch')
    result['evidence'] = tactile_evidence(folder/'touch.hand.npz')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--native', type=Path, default=tactile_trial.FOLDER)
    parser.add_argument('--warp', type=Path, default=OUT/'94126_00')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--replay', action='store_true', help='Also reconstruct all 66 channels from the motor trace')
    args = parser.parse_args()
    pairs = native(args.native)
    complete = [p for p in pairs if 'change_N' in p]
    if complete:
        print('Paired median peaks (N):', median(p['control_N'] for p in complete),
              '->', median(p['touch_N'] for p in complete))
    results = dict(pairs=pairs, native_demo=tactile_evidence(args.native/'00_push_touch.hand.npz'),
                   warp=warp(args.warp))
    if args.replay:
        from experiments.feedback.audit_touch import verify
        audit = verify(args.native)
        if audit != json.loads((args.native/'audit.json').read_text()):
            raise ValueError('Changed demo audit')
        results['replay'] = audit
    for name in ('observer', 'early', 'touch'):
        row = results['warp'][name]
        print('Warp', name, row['success'], row.get('metrics', row)['limits']['fork_n']['peak'])
    print('Warp tactile evidence:', results['warp']['evidence'])
    if args.output:
        with args.output.open('x') as out:
            json.dump(results, out, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
