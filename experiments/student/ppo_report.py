"""Validate the fresh PPO run and paired physical comparisons, without Modal."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import torch

from experiments.student.split import representatives

ROOT = Path('out/expert/fit02')
OLD = Path('out/expert/fit01/checkpoint_0024.pt')
NEW = ROOT/'checkpoint_0040.pt'
SPLIT = Path(__file__).with_name('split01.json')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def training(train_set):
    old = torch.load(OLD,map_location='cpu',weights_only=True)
    fresh = torch.load(NEW,map_location='cpu',weights_only=True)
    meta = fresh['meta']
    cfg = read(ROOT/'config.json')
    if (meta['env'] != old['meta']['env'] or cfg['env'] != meta['env'] or meta['controller'] != 'hybrid-v1'
            or {Path(n).stem for n in meta['refs']} != train_set.keys() or meta['iteration'] != 40):
        raise ValueError('Checkpoint mismatch')
    if (not all(torch.isfinite(v).all() for v in fresh['state'].values()) or
            torch.equal(old['state']['actor.4.weight'],fresh['state']['actor.4.weight'])):
        raise ValueError('Invalid or unchanged policy')
    plan = read(ROOT/'windows.json')
    log = [json.loads(line) for line in (ROOT/'train.log').read_text().splitlines() if line.startswith('{')]
    actual = [r for r in log if 'window' in r]
    stats = [r for r in log if 'iter' in r]
    if (len(plan) != 40 or [r['iter'] for r in stats] != list(range(1,41)) or stats[-1] != meta['stats']
            or any(r['kl'] <= 0 or r['physics_steps'] <= 0 for r in stats)):
        raise ValueError('Incomplete training log')
    seen, states = set(),set()
    phases: Counter = Counter()
    pushes = 0
    for step,(windows,observed) in enumerate(zip(plan,actual,strict=True),start=1):
        if observed['window'] != step or len(windows) != 10:
            raise ValueError('Missing rollout')
        for w,r in zip(windows,observed['starts'],strict=True):
            name = r['name']
            if (Path(w['ref_path']).stem != name or r['phase'] != w['phase']
                    or train_set[name]['seed'] != r['seed']):
                raise ValueError('Unplanned training window')
            seen.add(name)
            phases[r['phase']] += 1
            pushes += len(w.get('pushes',[]))
            if r['phase'] == 'student':
                if not r['verified'] or Path(w['prefix']).stem != name:
                    raise ValueError('Bad handoff')
                states.add((name,r['tick']))
    if seen != train_set.keys() or len(states) != 24:
        raise ValueError('Missing training scenarios')
    return dict(train_refs=len(seen),seeds=len({v['seed'] for v in train_set.values()}),windows=dict(phases),
                pushes=pushes,unique_handoffs=len(states),updates=len(stats),physics_steps=stats[-1]['physics_steps'],
                actions=cfg['ppo']['rollout_steps']*sum(phases.values()),sha256=digest(NEW),old_sha256=digest(OLD),
                split_sha256=digest(SPLIT))


def paired(results):
    new = results['new']
    if not new or any(r.keys()!=new.keys() for r in results.values()):
        raise ValueError('Unpaired comparison')
    return dict(n=len(new),passed={k:sum(r.values()) for k,r in results.items()},
                changes={k:dict(gained=[n for n in new if new[n] and not r[n]],
                                lost=[n for n in new if r[n] and not new[n]])
                         for k,r in results.items() if k!='new'})


def summarize():
    parts = read(SPLIT)
    fit = training(parts['train'])
    report = {'training':fit}
    for key in ('val','test'):
        group = parts[key]
        results, failures = {}, {}
        for mode,folder in [('base',ROOT/'base'),('old',Path('out/student01/compat')),('new',ROOT/key)]:
            results[mode] = {}
            errors: Counter = Counter()
            for name in group:
                row = read(folder/(name+'.json'))
                p = row['physical']
                if (row['name'] != name or Path(p['reference']).stem != name or p['start'] != 0 or p['pushes']
                        or p['mode'] != ('base' if mode=='base' else 'ppo')
                        or p['completed'] != p['audit']['physical']
                        or (p['completed'] and p['tick'] != group[name]['samples'])
                        or (mode=='new' and row['sha256'] != fit['sha256'])
                        or (mode=='old' and p['checkpoint'] != '/expert.pt')):
                    raise ValueError(f'Bad audit for {mode}/{name}')
                results[mode][name] = p['completed']
                if not p['completed']:
                    errors[p['failure'].split(' at ')[0]] += 1
            failures[mode] = dict(errors)
        seeds = list(representatives(group))
        report[key] = dict(episodes=paired(results),failures=failures,
                           representatives=paired({k:{n:r[n] for n in seeds} for k,r in results.items()}))
    offsets, joint_errors = [],[]
    for index in (15,21):
        results = {k:{} for k in ('base','old','new')}
        for name in representatives(parts['val']):
            prefix = read(ROOT/'capture'/(name+'.json'))['prefix']
            probe = read(ROOT/'probe'/(name+'.json'))
            if probe['prefix'] != prefix or probe['name'] != name:
                raise ValueError('Mismatched probe')
            state = next(e for e in probe['errors'] if e['index']==index)
            offsets.append(1000*state['old_new_delta_rad'])
            joint_errors.append(1000*state['max_rad'])
            ticks = {state['tick']}
            for mode in results:
                folder = 'zero' if mode=='base' else mode
                row = read(ROOT/folder/f'{name}_{index}.json')
                ticks.add(row['start']['tick'])
                if (row['prefix'] != prefix or row['mode'] != folder or row['index'] != index
                        or row['name'] != name or not row['start']['verified']
                        or row['sha256'] != fit['sha256' if mode=='new' else 'old_sha256']
                        or row['success'] != row['audit']['physical']
                        or (row['success'] and row['stop'] != parts['val'][name]['samples'])):
                    raise ValueError(f'Bad recovery {folder}/{name}/{index}')
                results[mode][name] = row['success']
            if len(ticks)!=1 or ticks.pop()//100 != index:
                raise ValueError('Different student states')
        report[f'val_after_{index}'] = paired(results)
    report['handoff_probe'] = dict(n=len(joint_errors),max_joint_error_mrad=[min(joint_errors),max(joint_errors)],
                                   max_policy_difference_mrad=[min(offsets),max(offsets)])
    return report


if __name__ == '__main__':
    print(json.dumps(summarize(),indent=2,allow_nan=False))
