"""Matched physical comparison with the same stream_v1 policy on unseen resets.

Each trial starts its own process. The candidate combines three low-level
changes; this is not an attribution study for the individual changes.
"""
import argparse
import hashlib
import json
from statistics import median
import subprocess
import sys
import time

from coforobo.night.night_pairs import comparison, groups, passed
from coforobo.night.night_shift import NIGHT, ROOT, atomic, stamp, verify

CONFIG = dict(yaw_damping=1.5, descent_lead_ms=38., relief_mm=1.2)
METHODS = ('stock', 'adaptive')
DIRECTORY = NIGHT / 'servo_8893'


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def settings(method):
    if method not in METHODS:
        raise ValueError(f'Unknown servo method: {method}')
    stock = method == 'stock'
    return dict(actor='stream_v1', actor_sha=digest(NIGHT / 'stream_v1.pt'),
                observer_sha=None if stock else digest(NIGHT / 'wrist_observer_v1.npz'),
                servo={} if stock else CONFIG)


def single(method, suite, seed, index):
    import torch
    from coforobo.world.h2_servo import Servo
    from coforobo.night.night_trial import evaluate
    from coforobo.world.wrist_observer import CHECKPOINT, WristObserver

    torch.set_num_threads(1)
    config = settings(method)

    def adaptive(model):
        return Servo(model, **config['servo'], observer=WristObserver(CHECKPOINT))

    row = evaluate(config['actor'], seed, index, suite,
                   servo_factory=adaptive if method == 'adaptive' else None)
    row.update(method=method, **config)
    return row


def jobs(seed, count):
    for i in range(count):
        for suite in ('stationary', 'push'):
            for method in (METHODS if i % 2 == 0 else METHODS[::-1]):
                yield method, suite, seed, i


def compare_servo(rows):
    by_group = groups(rows)
    result = {}
    for suite in ('stationary', 'push'):
        stock = by_group['stock', suite]
        adaptive = by_group['adaptive', suite]
        score = comparison(stock, adaptive)
        common = [case for case in score['cases'] if passed(stock[case]) and passed(adaptive[case])]
        # Never report peak improvements on missed contacts as better control.
        for name, group in [('stock', stock), ('adaptive', adaptive)]:
            peaks = [group[key]['fork_n'] for key in common]
            score[name+'_fork_median_N'] = median(peaks) if common else None
        result[suite] = score
    return result


def report(directory=DIRECTORY, seed=8893, count=6, complete=False):
    rows = {}
    expected = {method: settings(method) for method in METHODS}
    for method, suite, seed_id, i in jobs(seed, count):
        path = directory / f'{method}_{suite}_{i:02d}.json'
        if not path.exists():
            if complete:
                raise RuntimeError(f'Missing trial: {path}')
            continue
        row = json.loads(path.read_text())
        if ((row['method'], row['suite'], row['seed'], row['index']) != (method, suite, seed_id, i)
                or any(row[k] != v for k, v in expected[method].items())):
            raise ValueError(f'Trial identity mismatch: {path}')
        rows[path.stem] = row
    if rows:
        verify(rows)
    return compare_servo(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=8893)
    parser.add_argument('--count', type=int, default=6)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--until', type=int)
    parser.add_argument('--trial', nargs=4)
    args = parser.parse_args()
    if args.trial:
        method, suite, seed, index = args.trial
        print(json.dumps(single(method, suite, int(seed), int(index)), allow_nan=False))
        return
    if not 1 <= args.count <= 12:
        parser.error('Choose a count from 1 to 12')
    directory = NIGHT / f'servo_{args.seed}'
    directory.mkdir(exist_ok=True, parents=True)
    if not (args.report or args.verify):
        for method, suite, seed, i in jobs(args.seed, args.count):
            if ((args.until and time.time() > args.until-300) or (NIGHT / 'STOP').exists()
                    or (directory / 'STOP').exists()):
                break
            target = directory / f'{method}_{suite}_{i:02d}.json'
            if target.exists():
                continue
            cmd = [sys.executable, '-u', '-m', 'coforobo.night.servo_series', '--trial', method, suite, str(seed), str(i)]
            print(stamp(time.time()), 'start', target.stem, flush=True)
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, timeout=300, cwd=ROOT)
            row = json.loads(result.stdout.strip().splitlines()[-1])
            atomic(target, json.dumps(row, indent=2, allow_nan=False))
            print(stamp(time.time()), row.get('failure', 'pass'), flush=True)
    scores = report(directory, args.seed, args.count, args.verify)
    for suite, score in scores.items():
        print(suite, score['baseline_pass'], '->', score['candidate_pass'], '/', score['pairs'],
              'median N on shared successes:', score['stock_fork_median_N'], score['adaptive_fork_median_N'])


if __name__ == '__main__':
    main()
