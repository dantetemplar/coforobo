"""Bounded, sequential WBC-Mjlab trials with paired disturbances and independent scoring."""
import argparse
import json
import os
import shlex
import subprocess
import time

import numpy as np

from coforobo.night.audit_warp import check, limits, load
from coforobo.night.night_shift import ROOT, NIGHT, atomic, stamp
from coforobo.world.wrist_observer import CHECKPOINT, WristObserver

WBC = ROOT / 'wbc/.venv/bin/python'


def cases(seed, count):
    from coforobo.night.night_trial import condition
    for i in range(count):
        scene, impulse = condition(seed, i, 'push')
        # The MuJoCo suite uses 25 ms. Preserve impulse when rounding to a
        # single 20 ms WBC control interval. Both methods get identical inputs.
        ms, fx, fy = impulse
        push = [20*round(ms/20), float(fx*1.25), float(fy*1.25)]
        for disturbance in ([push, None] if i % 2 == 0 else [push]):
            for method in ('stream_v1', 'dino'):
                yield dict(seed=seed, index=i, method=method, scene=scene.tolist(), disturbance=disturbance)


def command(job, output):
    method = job['method']
    model = ['--dino'] if method == 'dino' else ['--stream', method]
    force = [] if job['disturbance'] is None else ['--wrench', *map(str, job['disturbance'])]
    observer = ['--wrist-observer', str(CHECKPOINT)] if job.get('observer') else []
    return [str(WBC), '-u', 'policy_warp.py', *model, '--full', '--scene', *map(str, job['scene']),
            *force, *observer, '--relief-mm', '1', '--output', str(output)]


def assess(job, path):
    log = load(path)
    if list(log['scene']) != job['scene'] or list(log.get('disturbance', [])) != (job['disturbance'] or []):
        raise ValueError('Saved reset does not match manifest')
    if ('stream_code' in log) != (job['method'] == 'stream_v1'):
        raise ValueError('Saved controller does not match manifest')
    if float(log['max_relief_mm']) != 1.:
        raise ValueError('Wrong compliance')
    if ('wrist_weights' in log) != bool(job.get('observer')):
        raise ValueError('Wrong wrist controller')
    if job.get('observer'):
        observer = WristObserver(CHECKPOINT)
        if (not np.array_equal(observer.weights, log['wrist_weights'])
                or float(log['wrist_intercept']) != observer.intercept):
            raise ValueError('Unexpected observer parameters')
    try:
        return {'metrics': check(log), 'success': True}
    except ValueError as exc:
        return {'failure': str(exc), 'success': False, 'limits': limits(log)}


def trial(job, prefix, timeout):
    archive = prefix.with_suffix('.npz')
    logfile = prefix.with_suffix('.log')
    cmd = command(job, archive)
    if archive.exists() or logfile.exists():
        raise FileExistsError(f'Preserve and inspect incomplete run before resuming: {prefix}')
    env = dict(os.environ, MUJOCO_GL='egl', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='2')
    started = time.monotonic()
    with logfile.open('x') as out:
        try:
            process = subprocess.run(cmd, cwd=ROOT, timeout=timeout, env=env,
                                     stdout=out, stderr=subprocess.STDOUT)
            status = process.returncode
        except subprocess.TimeoutExpired:
            status = 'timeout'
    row = dict(**job, returncode=status, elapsed_s=round(time.monotonic()-started, 2),
               command=shlex.join(cmd), finished=stamp(time.time()))
    if archive.exists():
        row.update(assess(job, archive))
        if status != 0 and row['success']:
            row.update(success=False, failure='Online evaluation failed despite post-hoc check')
    else:
        lines = logfile.read_text(errors='replace').strip().splitlines()
        message = lines[-1] if lines else 'No output'
        row.update(success=False, failure=message)
        # Explicit actor refusal is an unsuccessful trial, not an infrastructure error.
        row['execution_error'] = not any(reason in message for reason in (
            'Discontinuous action', 'inconsistent with joint history', 'Unfamiliar joint history',
            'Early termination', 'Missing binocular', 'Invalid policy action window'))
    atomic(prefix.with_suffix('.json'), json.dumps(row, indent=2, allow_nan=False))
    return row


def name(job):
    kind = 'static' if job['disturbance'] is None else 'push'
    return f"{job['index']:02d}_{kind}_{job['method']}"


def observer_summary(directory, original):
    """Only compare the matched streaming actor with and without learned compliance."""
    rows = [json.loads(p.read_text()) for p in sorted(directory.glob('*.json'))]
    matched = []
    for row in rows:
        if not row.get('observer') or row['method'] != 'stream_v1':
            raise ValueError('Expected observer-only records')
        path = original / (name(row)+'.json')
        if not path.exists():
            continue
        baseline = json.loads(path.read_text())
        if any(row[k] != baseline[k] for k in ('seed', 'index', 'method', 'scene', 'disturbance')):
            raise ValueError('Not a matched compliance comparison')
        matched.append((baseline['success'], row['success']))
    print(len(rows), 'observer trials;', len(matched), 'paired;',
          sum(x for x, _ in matched), '->', sum(y for _, y in matched), flush=True)
    return rows


def summary(directory):
    rows = [json.loads(p.read_text()) for p in sorted(directory.glob('*.json'))]
    for kind in ('push', 'static'):
        results = {}
        for candidate in ('dino', 'stream_v1'):
            results[candidate] = {r['index']: r for r in rows if r['method'] == candidate and
                                  (r['disturbance'] is None) == (kind == 'static')}
        shared = sorted(set(results['dino']) & set(results['stream_v1']))
        for i in shared:
            a = results['dino'][i]
            b = results['stream_v1'][i]
            if a['scene'] != b['scene'] or a['disturbance'] != b['disturbance']:
                raise ValueError('Mixed reset or push')
        print(kind, len(shared), 'paired;', {k: sum(v[i]['success'] for i in shared)
                                            for k, v in results.items()}, flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=9741)
    parser.add_argument('--count', type=int, default=6)
    parser.add_argument('--until', type=int, help='Stop launching trials before this Unix time')
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--observer', action='store_true',
                        help='Separate stream_v1 study using the learned finger-load observer')
    args = parser.parse_args()
    if not 1 <= args.count <= 12:
        parser.error('Choose 1 to 12 paired cases')
    original = NIGHT / f'warp_{args.seed}'
    directory = NIGHT / f'observer_{args.seed}' if args.observer else original
    directory.mkdir(exist_ok=True, parents=True)

    def report():
        return observer_summary(directory, original) if args.observer else summary(directory)

    if args.verify:
        rows = report()
        if not rows:
            raise RuntimeError('No completed trials')
        for row in rows:
            archive = directory / (name(row)+'.npz')
            if row.get('execution_error'):
                raise RuntimeError(f"Execution error in {name(row)}")
            if archive.exists():
                verified = assess(row, archive)
                if row['success'] != verified['success']:
                    raise RuntimeError('Saved audit mismatch')
            elif row['success'] or not archive.with_suffix('.log').exists():
                raise RuntimeError('Missing telemetry or refusal log')
        print(len(rows), 'verified records')
        return
    for job in cases(args.seed, args.count):
        if args.observer:
            if job['method'] != 'stream_v1':
                continue
            job['observer'] = True
        prefix = directory / name(job)
        if prefix.with_suffix('.json').exists():
            continue
        if (NIGHT / 'STOP').exists() or (directory / 'STOP').exists():
            break
        timeout = min(1800, args.until-time.time()-30) if args.until else 1800
        if timeout < 900:
            break
        print(stamp(time.time()), 'start', prefix.name, flush=True)
        row = trial(job, prefix, timeout)
        print(stamp(time.time()), row.get('failure', 'pass'), flush=True)
        if row.get('execution_error'):
            raise RuntimeError('Unexpected process error; see per-run log')
        report()


if __name__ == '__main__':
    main()
