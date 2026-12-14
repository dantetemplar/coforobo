"""Verify matched trials and publish both outcomes, including physical refusals."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.common.press_motion import travel
from experiments.tamping.press_net import PERIOD, Release


def compare(folder, prefix):
    pairs = {}
    for path in sorted(folder.glob(prefix+'_*_fixed')):
        if not path.is_dir():
            continue
        alt = path.with_name(path.name.removesuffix('fixed')+'learned')
        rows = [json.loads((p/'result.json').read_text()) for p in (path, alt)]
        a, b = rows
        for key in ('seed', 'scene', 'batch', 'speed_mm_s', 'environment', 'support', 'mujoco'):
            if a.get(key) != b.get(key):
                raise ValueError(f'Unmatched {key}')
        if [a['release'], b['release']] != ['fixed_14mm', 'learned']:
            raise ValueError('Wrong methods')
        item = pairs[a['seed']] = dict(speed=a['speed_mm_s'], initial=a['batch'])
        for p, r in zip((path, alt), rows, strict=True):
            outcome = item[r['release']] = {k: r.get(k) for k in (
                'task_success', 'failure', 'mean_fraction', 'least_fraction', 'initial_relief_mm', 'final_relief_mm',
                'inserted_mm', 'max_tilt_deg', 'max_offset_mm', 'pressure_center_mm', 'peak_N', 'heel_min_N')}
            if 'brake' in r['stages_ms']:
                count = r['stages_ms']['brake']-r['stages_ms']['press']
                outcome.update(press_ms=count, decision_mm=float(travel(r['speed_mm_s'])[count-1]))
            # Truncated attempts never get promoted to completions by this check.
            if (p/'audit.json').exists():
                audit = json.loads((p/'audit.json').read_text())
                if audit['task_success'] != r['task_success'] or max(audit['errors'].values()) > 1e-7:
                    raise ValueError('Physical replay mismatch')
                outcome['audit'] = audit
            elif r['task_success']:
                raise ValueError('Unaudited success')
        until = min(r['stages_ms'].get('brake', r['samples']) for r in rows)
        with np.load(path/'world.npz') as ctrl, np.load(alt/'world.npz') as learned:
            for k in ('qpos', 'ctrl', 'depth', 'tamp_n', 'patch_n'):
                np.testing.assert_array_equal(ctrl[k][:until], learned[k][:until])
            item['identical_ms'] = until
            if 'brake' not in b['stages_ms']:
                continue
            begin, end = [b['stages_ms'][key] for key in ('press', 'brake')]
            # Offline ablations only: how would the same sensor recording be classified?
            with np.load(alt/'telemetry.npz') as t:
                tau, touch = t['tau'][begin:end], t['touch'][begin:end]
            item['first_release_ms'] = {}
            for mode in ('live', 'freeze_touch', 'freeze_tau'):
                policy = Release(folder/'fit/release.npz')
                series = np.array([policy.observe(tau[0 if mode == 'freeze_tau' else i],
                                                  touch[0 if mode == 'freeze_touch' else i])
                                   for i in range(len(tau))])[::PERIOD]
                if mode == 'live':
                    np.testing.assert_allclose(series, learned['release_logits'], rtol=0., atol=1e-8)
                hits = np.flatnonzero(series.argmax(1))
                item['first_release_ms'][mode] = int(hits[0]*PERIOD) if hits.size else None
    if not pairs:
        raise ValueError('No pairs')
    return pairs


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('--prefix', default='seat')
    args = p.parse_args()
    result = compare(args.folder, args.prefix)
    with (args.folder/(args.prefix+'_pairs.json')).open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
    for seed, pair in result.items():
        print(seed, pair['fixed_14mm']['task_success'], pair['learned']['task_success'], pair.get('first_release_ms'))
