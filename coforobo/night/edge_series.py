"""Separate stress study: can a wider visual update window mitigate stale GRU frames?

Six new poses, each with a fresh late push, a 600 ms delayed late push, and a
600 ms delayed stationary control. The delay applies only to GRU inputs. The
experiment varies only the elbow cutoff; the independent thumb latch stays on.
With --sync, use a different seed and compare stale image/live encoder against
stale image/matched encoder. Both variants keep the extended elbow window.
"""
import argparse
from dataclasses import dataclass
import json
from statistics import median
import subprocess
import sys
import time

from coforobo.night.delay_series import simulate
from coforobo.night.night_shift import NIGHT, ROOT, atomic, stamp, verify
from coforobo.perception.sensor_series import checkpoint_sha

COUNT = 6


@dataclass(frozen=True)
class Protocol:
    seed: int
    suites: dict[str, int]
    limits: dict[str, float]

    @property
    def directory(self):
        return NIGHT / f'edge_{self.seed}'


EDGE = Protocol(68432, {'fresh': 0, 'stale': 600, 'stationary': 600}, {'base': 1.5, 'extended': 3.})
SYNC = Protocol(48100, {'stale': 600, 'stationary': 600}, {'live': 3., 'matched': 3.})


def reset(index, suite, study=EDGE):
    from coforobo.night.night_trial import condition
    scene, original = condition(study.seed, index, 'push')
    # Hold the force vector and scene fixed; no disturbance in the last control.
    return scene, None if suite == 'stationary' else [3000+50*(index % 3), *original[1:]]


def jobs(study=EDGE):
    for i in range(COUNT):
        for suite in study.suites:
            for choice in study.limits:
                yield i, suite, choice, f'{i:02d}_{suite}_{choice}'


def summary(rows, study=EDGE):
    table = []
    for suite in study.suites:
        indices = [i for i in range(COUNT) if all((i, suite, c) in rows for c in study.limits)]
        for i in indices:
            a, b = [rows[i, suite, c] for c in study.limits]
            if (a['scene'], a['push']) != (b['scene'], b['push']):
                raise ValueError('Mismatched lock study conditions')
        for choice in study.limits:
            trials = [rows[i, suite, choice] for i in indices]
            signals = [r for r in trials if r.get('stream_active_ms') is not None]
            premature = sum(r['push'] is not None and r['stream_active_ms'] < r['push'][0] for r in signals)
            locks = [r['stream_locked_ms'] for r in trials if r.get('stream_locked_ms') is not None]
            table.append(dict(suite=suite, choice=choice, delay=study.suites[suite], n=len(trials),
                              signals=len(signals), premature=premature,
                              lock_ms=median(locks) if locks else None,
                              success=sum('failure' not in r and r.get('dose') == 1 for r in trials)))
    return table


def read_study(study=EDGE, *, complete=False, regenerate=False):
    rows = {}
    checkpoint = checkpoint_sha('stream_v1')
    for i, suite, choice, stem in jobs(study):
        path = study.directory / (stem + '.json')
        if not path.exists():
            if complete:
                raise ValueError(f'Missing edge trial: {stem}')
            continue
        row = json.loads(path.read_text())
        if (row['seed'], row['index'], row['suite'], row['delay'], row['method'], row['checkpoint'],
                row['elbow_lock_z']) != (study.seed, i, suite, study.suites[suite], 'stream_v1',
                                         checkpoint, study.limits[choice]):
            raise ValueError(f'Bad lock study identity: {stem}')
        if row.get('gru_joint_delay', 0) != (study.suites[suite] if choice == 'matched' else 0):
            raise ValueError(f'Bad GRU joint delay: {stem}')
        if regenerate:
            scene, impulse = reset(i, suite, study)
            if scene.tolist() != row['scene'] or impulse != row['push']:
                raise ValueError(f'Wrong reset: {stem}')
        rows[i, suite, choice] = row
    if rows:
        verify(rows)
    return dict(observed=len(rows), planned=COUNT*len(study.suites)*len(study.limits), table=summary(rows, study))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--until', type=int)
    parser.add_argument('--trial', nargs=3)
    parser.add_argument('--sync', action='store_true', help='Separate GRU sensor alignment comparison')
    args = parser.parse_args()
    study = SYNC if args.sync else EDGE
    if args.trial:
        index, suite, choice = args.trial
        if choice not in study.limits or suite not in study.suites or int(index) not in range(COUNT):
            parser.error('Invalid edge trial')
        scene, impulse = reset(int(index), suite, study)
        trial = simulate(study.seed, int(index), suite, scene, impulse, study.suites[suite],
                         extend=study.limits[choice] == 3., synchronize=choice == 'matched')
        print(json.dumps(trial, allow_nan=False))
        return
    if not (args.verify or args.report):
        study.directory.mkdir(exist_ok=True, parents=True)
        for i, suite, choice, stem in jobs(study):
            if ((args.until and time.time() >= args.until-300) or (NIGHT / 'STOP').exists()
                    or (study.directory / 'STOP').exists()):
                break
            target = study.directory / (stem+'.json')
            if target.exists():
                continue
            cmd = [sys.executable, '-u', '-m', 'coforobo.night.edge_series', '--trial', str(i), suite, choice]
            if args.sync:
                cmd.append('--sync')
            print(stamp(time.time()), 'start', stem, flush=True)
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, timeout=300, cwd=ROOT)
            row = json.loads(result.stdout.strip().splitlines()[-1])
            atomic(target, json.dumps(row, indent=2, allow_nan=False))
            print(stamp(time.time()), row.get('failure', 'pass'), flush=True)
    report = read_study(study, complete=args.verify, regenerate=args.verify)
    for row in report['table']:
        print(row)


if __name__ == '__main__':
    main()
