"""Validate the entire declared recovery matrix, including negative outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def summarize(root: Path, bank: Path) -> dict:
    manifest = json.loads((root/'plan.json').read_text())
    plan = manifest['plan']
    if {k: v for k, v in manifest.items() if k != 'bank'} != json.loads((bank/'plan.json').read_text()):
        raise ValueError('Capture and intervention plans differ')
    rows = []
    for scene in plan['scenes']:
        path = bank/(scene+'.npz')
        with path.open('rb') as f:
            if hashlib.file_digest(f, 'sha256').hexdigest() != manifest['bank'][scene]:
                raise ValueError(f'Changed clean bank: {scene}')
        with np.load(path) as a:
            audit = json.loads(str(a['audit']))
            if not audit['physical'] or json.loads(str(a['hashes'])) != manifest['hashes']:
                raise ValueError(f'Invalid baseline: {scene}')
            length = audit['samples']
        for stage, start in plan['starts'].items():
            for duration in plan['durations']:
                name = f'{scene}_{stage}_{duration}'
                row = json.loads((root/(name+'.json')).read_text())
                if (row['scene'], row['stage'], row['start'], row['duration']) != (scene, stage, start, duration):
                    raise ValueError(f'Wrong intervention: {name}')
                rows.append(row)
                if row['student_failure']:
                    if row['results'] or not start < row['tick'] <= start + duration:
                        raise ValueError(f'Invalid student termination: {name}')
                    continue
                if row['tick'] != start + duration or set(row['results']) != set(plan['modes']):
                    raise ValueError(f'Incomplete comparison: {name}')
                if row['outside'] != any(row['initial'][k] > plan[k] for k in ('joint_mrad','tool_mm','rotation_deg')):
                    raise ValueError(f'Wrong recovery denominator: {name}')
                for mode, result in row['results'].items():
                    audit = result['audit']
                    if (result['physical'] != audit['physical'] or result['failure'] != audit['failure']
                            or not row['tick'] < result['stop'] <= length
                            or (result['physical'] and (result['stop'] != length or audit['samples'] != length
                                                       or result['failure'] or audit['grip_gaps_ms']))):
                        raise ValueError(f'Inconsistent audit: {name}, {mode}')
    valid = [r for r in rows if not r['student_failure']]
    outside = [r for r in valid if r['outside']]

    def counts(group):
        result = {}
        for mode in plan['modes']:
            outcomes = [r['results'][mode] for r in group]
            result[mode] = dict(physical=sum(v['physical'] for v in outcomes),
                                settled=sum(v['settled'] for v in outcomes),
                                both=sum(v['physical'] and v['settled'] for v in outcomes))
        return dict(n=len(group), modes=result)

    failures = [dict(scene=r['scene'], stage=r['stage'], duration=r['duration'],
                     failure=r['student_failure'] or r['results']['live']['failure'] or 'Not settled')
                for r in rows if r['student_failure'] or not all(r['results']['live'][k] for k in ('settled', 'physical'))]
    return dict(planned=len(rows), student_failures=len(rows)-len(valid), handoffs=counts(valid),
                outside=counts(outside), rejected=failures,
                by_scene={n: counts([r for r in valid if r['scene'] == n]) for n in plan['scenes']},
                live_vs_frozen_disagreements=sum(r['results']['live']['physical'] != r['results']['frozen']['physical']
                                                 for r in valid),
                residual_reactions=sum(r['results']['live']['reaction'] > 1e-6 for r in valid))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('bank', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.bank), indent=2, allow_nan=False))
