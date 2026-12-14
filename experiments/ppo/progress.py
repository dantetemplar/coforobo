"""Read-only PPO progress and matched deterministic evaluation results."""
import argparse
import json
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def compare(base, candidate, verdict):
    def index(rows):
        data = {(r['seed'], r['suite'], r.get('index', 0)): r for r in rows}
        if len(data) != len(rows):
            raise ValueError('Duplicate evaluation case')
        return data
    a, b = index(base), index(candidate)
    if not a or a.keys() != b.keys():
        raise ValueError('Mismatched evaluation sets')
    wins = losses = 0
    for k in a:
        if (a[k]['scene'], a[k]['push']) != (b[k]['scene'], b[k]['push']):
            raise ValueError('Different evaluation conditions')
        wins += b[k][verdict] and not a[k][verdict]
        losses += a[k][verdict] and not b[k][verdict]
    return dict(n=len(a), before=sum(r[verdict] for r in base), after=sum(r[verdict] for r in candidate),
                wins=wins, losses=losses)


def paired(rows):
    pairs = {}
    for r in rows:
        pair = pairs.setdefault((r['seed'], r.get('index', 0)), {})
        if r['suite'] in pair:
            raise ValueError('Repeated scene')
        pair[r['suite']] = r
    delays = []
    both = false = reviews = pushed = static = 0
    for pair in pairs.values():
        if set(pair) != {'push', 'stationary'}:
            raise ValueError('Incomplete scene pair')
        p, s = pair['push'], pair['stationary']
        if p['scene'] != s['scene'] or not p['push'] or s['push'] is not None:
            raise ValueError('Reset or impulse mismatch')
        both += p['task_success'] and s['task_success']
        pushed += p['task_success']
        static += s['task_success']
        false += s.get('adaptation', {}).get('false_correction', False)
        reviews += sum(r.get('contact', {}).get('review', False) for r in (p, s))
        delay = p.get('adaptation', {}).get('reaction_ms')
        if delay is not None:
            delays.append(delay)
    # Continuous visual memory has no discrete motion-trigger timestamp.
    discrete = not any(r.get('policy') in ('transformer', 'joint_ppo') for r in rows)
    return dict(pairs=len(pairs), both_completed=both, stationary=static, pushed=pushed,
                reactions=len(delays) if discrete else None, median_reaction_ms=median(delays) if delays else None,
                stationary_false_corrections=false if discrete else None, contact_reviews=reviews)


def summary(folder):
    latest = read(folder/'latest.json')
    config = read(folder/'config.json')
    warp = config.get('backend') == 'Wbc-H2-Pickup'
    v2 = config.get('criterion') == 'barista-v2'
    joint = v2 and 'test_pairs' in config
    verdict = 'task_success' if v2 else ('success' if warp else 'dual')
    step = latest['iteration']
    if not (folder/latest['checkpoint']).is_file():
        raise ValueError('Incomplete checkpoint')
    log = [read(folder/f'train_{i:04d}.json') for i in range(1, step+1)]
    train = [r for batch in log for r in batch['trials']]
    if sum(r['transitions' if joint else 'decisions'] for r in train) != latest['samples']:
        raise ValueError('Transition count mismatch')
    trained_on = {r['seed'] for r in train}
    scores = {}
    for key in ('validation', 'test'):
        initial = folder/f'{key}_0000.json'
        if not initial.exists():
            continue
        baseline = read(initial)
        for path in sorted(folder.glob(f'{key}_*.json')):
            if path == initial:
                continue
            candidate = read(path)
            if joint:
                if any(r['seed'] != config['test_seed'] or r['policy'] != 'joint_ppo' for r in baseline+candidate):
                    raise ValueError('Different joint evaluation split')
            if any(r['seed'] in trained_on or (not joint and r['mode'] != key) for r in baseline+candidate):
                raise ValueError('Training and evaluation overlap')
            scores[path.stem] = compare(baseline, candidate, verdict)
            if v2:
                scores[path.stem].update(base=paired(baseline), candidate=paired(candidate))
    return dict(backend=config.get('backend', 'MuJoCo / Joint PPO' if joint else 'MuJoCo'),
                step=step, planned=config['updates'],
                criterion=config.get('criterion', 'legacy'), adaptation=paired(train) if v2 else None,
                decisions=latest['samples'], train_attempts=len(train),
                train_pass=sum(r[verdict] for r in train),
                last_reward=log[-1]['reward' if joint else 'mean_reward'] if step else None,
                seconds_per_update=median(r['seconds'] for r in log) if step else None,
                deterministic=scores, checkpoint=str(folder/latest['checkpoint']),
                stop_requested=(folder/'STOP').exists())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders', type=Path, nargs='*')
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]/'out/contact_rl'
    for folder in args.folders or [root/name for name in ('joint_ppo_01', 'barista_ppo_02', 'barista_warp_02',
                                                       'full_ppo_01', 'warp_ppo_01')]:
        if (folder/'latest.json').exists():
            print(json.dumps(summary(folder), indent=2, allow_nan=False))
