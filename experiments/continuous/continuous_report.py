"""Verify stream-bc-01 matched trials and summarize without pooling incompatible tests."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.perception.dino_encoder import digest
from experiments.common.cell_teacher import save
from experiments.paired.paired_lift import score


def load(path):
    return json.loads(path.read_text())


def check_prefix(original, other, donor, tick):
    count = (tick-600)//100
    with np.load(original) as a, np.load(other) as b, np.load(donor) as d:
        for k in ('qpos', 'qvel', 'ctrl', 'desired'):
            np.testing.assert_array_equal(a[k][:tick], b[k][:tick])
        x = b['rgb']
        np.testing.assert_array_equal(a['live'][:count], x[:count])
        replacement = d['live']
        ids = np.minimum(np.arange(count, len(x)), len(replacement)-1)
        np.testing.assert_array_equal(replacement[ids], x[count:])
        n = min(len(a['desired']), len(b['desired']))
        return float(1000*abs(a['desired'][tick:n]-b['desired'][tick:n]).max())


def summarize(root):
    model = digest(root/'v4/actor.pt')
    plan = load(root/'fresh_protocol.json')

    def pickup(label, i):
        folder = root/label
        row = load(folder/'result.json')
        if row['actor'] != model or row['index'] != i:
            raise ValueError(label)
        with np.load(folder/'world.npz') as data:
            w = {k: data[k] for k in ('qpos', 'mat_n', 'fork_n', 'grip_n')}
            stats = score(w, row['failure'])
            if any(row[k] != v for k, v in stats.items()):
                raise ValueError('Different lift score: '+label)
            if row['success'] and (row['samples'] != 6900 or row['frames'] != 63):
                raise ValueError('Incomplete success')
            stats['max_gain_from_1600'] = float(data['gain'][10:].max(initial=0.))
        return dict(label=label, **stats), row

    trials = []
    for i in plan['indices']:
        label = f'fresh{i}'
        stats, ref = pickup(label, i)
        if ref['seed'] != plan['seed'] or ref['push'] or ref['donor'] or ref['blind'] or ref['reflex']:
            raise ValueError('Expected clean test')
        cases = dict(live=stats)
        if i in plan['counterfactual_cases']:
            for name in ('blind','first','late','later','touch','torque','700','1600'):
                group = 'exact' if name.isdigit() else ('swap' if name in ('blind','first','late') else 'mute')
                key = f'{group}{i}_{name}'
                stats, info = pickup(key, i)
                if (info['domain'] != ref['domain'] or info['blind'] != (name == 'blind') or
                        info.get('mute') != (name if name in ('touch','torque') else None) or
                        info['push'] or info['reflex']):
                    raise ValueError(key)
                if name.isdigit():
                    stats['max_change_mrad'] = check_prefix(root/label/'world.npz', root/key/'world.npz',
                                                            root/f'fresh{i^1}'/'world.npz', int(name))
                cases[name] = stats
        trials.append(cases)
    air = []
    for i, index in enumerate((0,1,3,6)):
        pair = {}
        for method in ('base','fast'):
            key = f'shock{i}_{method}'
            stats, info = pickup(key, index)
            if info['seed'] != 90277:
                raise ValueError('Different stress test scene')
            if method == 'base':
                ref = info
            if info['domain'] != ref['domain'] or info['push'] != ref['push'] or bool(info['reflex']) != (method == 'fast'):
                raise ValueError('Unmatched impulse')
            start, span, fx, fy = info['push']
            with np.load(root/key/'world.npz') as w:
                at = int(start)-1
                if (w['qpos'][at,55]-w['qpos'][0,55] <= .110 or w['grip_n'][at].min() <= .5 or
                        w['mat_n'][at] >= .1 or w['fork_n'][at] >= .25):
                    raise ValueError('Not held before impulse')
            ms = int(np.clip(stats['samples']-start, 0, span))
            pair[method] = dict(**stats, push=info['push'], applied_ms=ms, impulse_Ns=float(np.hypot(fx,fy)*ms*.001))
        air.append(pair)
    baseline, fusion = load(root/'air/test.json')
    branches = load(root/'air/ablation.json')
    if branches['fusion'] != fusion:
        raise ValueError('Branch replay differs')
    branches['baseline'] = baseline
    short = {}
    for name, rows in branches.items():
        for a,b in zip(rows, baseline, strict=True):
            if any(a[k] != b[k] for k in ('route','start','span','fx','fy')):
                raise ValueError('Unmatched short branch')
        short[name] = dict(success=sum(r['success'] for r in rows), n=len(rows),
                           quiet=sum(not (r['fx'] or r['fy']) for r in rows),
                           mean_grip_N=float(np.mean([r['mean_N'] for r in rows])))
    transfer, replays = [], {}
    for name in ('fresh0','shock0_fast','full0','full1'):
        rep = load(root/name/'replay.json')
        replays[name] = max(rep['max_errors'].values())
        if replays[name] != 0.:
            raise ValueError(name)
        if name.startswith('full'):
            result = load(root/name/'result.json')
            hull = load(root/name/'shell.json')
            if load(root/name/'clearance.json')['intersections'] or not result['success']:
                raise ValueError('Physical transfer failed')
            for side in ('left','right'):
                if hull[side]['max_gap_mm'] > .25 or hull[side]['max_inside_mm'] > .5:
                    raise ValueError('Visible hull mismatch')
            transfer.append({k:result[k] for k in ('samples','peak_N','max_tilt_deg','heel_min_N','hold','spill')})
    skills = {}
    for name in ('whole','balanced'):
        rows = load(root/name/'branches.json')
        skills[name] = {task:{method:sum(r[method]['local_success'] for r in rows if r['task'] == task)
                              for method in ('teacher','normal','swapped')} for task in ('fork','button','tamp')}
    matched = {k:sum(trials[i][k]['success'] for i in plan['counterfactual_cases']) for k in trials[0]}
    return dict(model=model, trials=trials, matched_success=matched,
                live_success=sum(r['live']['success'] for r in trials), air=air, short=short, replays=replays,
                teacher_transfer=transfer, local_skills=skills,
                autonomous=[load(root/f'autonomous{s}/result.json') for s in (935226,936513)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = summarize(args.root)
    path = args.root/'summary.json'
    if args.check:
        if load(path) != result:
            raise ValueError('Report mismatch')
    else:
        save(path, result)
    print(result['live_success'], result['matched_success'], result['short'])
