"""Fresh 1 kHz MuJoCo retest with simultaneous native and 20 ms net-force scoring.

Six pushes and three stationary controls; stream_v1 either unmodified or with
the fixed 1 mm finger observer. Both see only H2 stereo and proprioception.
Neither the native force sensors nor the post-hoc verdict feed back to the robot.
"""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

import numpy as np

from coforobo.night.force_audit import CONTACTS, describe
from coforobo.night.night_shift import NIGHT, ROOT, atomic, stamp, verify
from coforobo.night.servo_series import digest
from coforobo.world.wrist_observer import CHECKPOINT, WristObserver

SEED = 55882
DIRECTORY = NIGHT / f'dual_{SEED}'
MODES = ('stock', 'observer')
EARLY_SEED = 66742
EARLY_MODES = ('observer', 'early')
EARLY_DIR = NIGHT / f'dual_{EARLY_SEED}'
LIMITS = {'stock': 0, 'observer': 1., 'early': 1.4}


class EarlyObserver(WristObserver):
    """Earlier soft onset; same regression weights, no measured contact input."""
    def fraction(self, target, measured):
        return float(np.clip((self.estimate(target, measured) - 5.5)/4., 0., 1.))


def wrist_servo(robot, mode):
    from coforobo.world.h2_servo import Servo
    predictor = {'observer': WristObserver, 'early': EarlyObserver}[mode]
    return Servo(robot, relief_mm=LIMITS[mode], observer=predictor(CHECKPOINT))


def replay_relief(target, measured, mode):
    """Independent batched sensor calculation and causal 1 kHz filter replay."""
    onset = {'observer': 7., 'early': 5.5}[mode]
    values = WristObserver(CHECKPOINT).estimate(target, measured)
    demands = LIMITS[mode] * np.clip((values-onset)/4., 0., 1.)
    state = 0.
    result = []
    for value in demands:
        state += (.022 if value > state else .009) * (value-state)
        result.append(state)
    return np.asarray(result)


def cases(modes=MODES):
    for i in range(6):
        for suite in (('push', 'stationary') if i % 2 == 0 else ('push',)):
            for mode in modes if i % 2 == 0 else modes[::-1]:
                yield i, suite, mode, f'{i:02d}_{suite}_{mode}'


def config(index, suite, mode, seed=SEED):
    return dict(seed=seed, index=index, suite=suite, mode=mode, method='stream_v1',
                actor_sha=digest(NIGHT / 'stream_v1.pt'), relief_mm=LIMITS[mode],
                observer_sha=digest(CHECKPOINT) if mode != 'stock' else None)


def measure(index, suite, mode, archive, seed=SEED):
    import mujoco as mj
    import torch
    from coforobo.night.force_audit import ForceTrace
    from coforobo.world.grind import CycleError
    from coforobo.perception.head_camera import ROWS, COLS
    from coforobo.night.night_trial import condition
    from coforobo.policies.run_dino import episode
    from coforobo.policies.run_policy import Referee
    from coforobo.policies.run_stream import create_actor
    torch.set_num_threads(1)
    scene, push = condition(seed, index, suite)
    settings = config(index, suite, mode, seed)
    result = dict(**settings, scene=scene.tolist(), push=push)
    trace = ForceTrace()
    model = trace.model
    model.body('grinder').pos[:2] += scene[3:]
    relief, commands, encoders = [], [], []
    capture = seed == EARLY_SEED and (index, suite, mode) == (0, 'push', 'early')
    output = archive.parent / 'first_push_episode.npz'
    if capture and output.exists():
        raise FileExistsError(output)

    class Metered(Referee):
        def step(self, t, target):
            if seed == EARLY_SEED:
                hand = self.cycle.pos[24:31]
                commands.append(target[hand].copy())
                encoders.append(self.cycle.data.qpos[hand].copy())
            super().step(t, target)
            row = self.cycle.trace
            trace.sample(self.cycle.data, row['fork_n'][-1], row['pad_n'][-1])
            relief.append(self.cycle.servo.relief*1000)

    def servo(robot):
        return wrist_servo(robot, mode)

    actor = create_actor('stream_v1')
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        try:
            result.update(episode(model, renderer, scene, actor=actor, telemetry=result, push=push,
                                  referee_type=Metered, servo_factory=servo if mode != 'stock' else None,
                                  save=capture, output=output if capture else None))
        except (CycleError, ValueError) as error:
            result['failure'] = str(error)
    if 'failure' not in result:
        trace.summary()  # require consistency with the original contact accumulation
    hand_data = {}
    if seed == EARLY_SEED:
        hand_data = dict(target=commands[:len(relief)], encoders=encoders[:len(relief)])
    with archive.open('xb') as out:
        np.savez_compressed(out, scene=scene, push=push or [], mode=mode, dt=.001, relief_mm=relief, **hand_data,
                            normal=trace.normal, measured=trace.measured, manual=trace.manual)
    return result


def verdict(row, archive):
    with np.load(archive, allow_pickle=False) as data:
        np.testing.assert_array_equal(data['scene'], row['scene'])
        np.testing.assert_array_equal(data['push'], row['push'] or [])
        normal, vectors, relief = data['normal'], data['measured'], data['relief_mm']
        n = len(normal)
        if (str(data['mode']) != row['mode'] or float(data['dt']) != .001 or n > 28200
                or not np.isfinite(relief).all() or relief.shape != (n,)
                or (n and (relief.min() < 0 or relief.max() > row['relief_mm']+1e-8))):
            raise ValueError('Bad force audit configuration')
        np.testing.assert_allclose(vectors, data['manual'], atol=1e-8, rtol=0., equal_nan=False)
        if row.get('seed') == EARLY_SEED and n:
            predicted = replay_relief(data['target'], data['encoders'], row['mode'])
            np.testing.assert_allclose(predicted, relief, atol=1e-8, rtol=0., equal_nan=False)
    if 'failure' in row:
        return dict(samples=n, native=False, dual=False, failure=row['failure'])
    if normal.shape != (28200, 2) or vectors.shape != (28200, 2, 3):
        raise ValueError('Incomplete contact archive')
    summary = {k: describe(normal[:, i], vectors[:, i], limit) for i, (k, _, _, limit) in enumerate(CONTACTS)}
    if any(v['normal_peak_N'] > v['limit_N'] for v in summary.values()) or summary['fork']['normal_peak_N'] != row['fork_n']:
        raise ValueError('Bad native load score')
    dual = all(v['vector_20ms_peak_N'] <= v['limit_N'] for v in summary.values())
    return dict(samples=n, native=True, dual=dual, **summary)


def instantaneous(score):
    """Extra retrospective diagnostic, not used to select or modify trial outcomes."""
    return score['dual'] and all(score[k]['vector_1ms_peak_N'] <= limit for k, _, _, limit in CONTACTS)


def paired(rows, modes=MODES):
    result = []
    for suite in ('push', 'stationary'):
        shared = [i for i in range(6) if all((i, suite, mode) in rows for mode in modes)]
        if not shared:
            continue
        for i in shared:
            a, b = [rows[i, suite, mode] for mode in modes]
            if (a['scene'], a['push']) != (b['scene'], b['push']):
                raise ValueError('Mismatched dual-force conditions')
        both = [i for i in shared if all(rows[i, suite, mode]['score']['native'] for mode in modes)]
        for mode in modes:
            scores = [rows[i, suite, mode]['score'] for i in shared]
            peaks = [rows[i, suite, mode]['score']['fork']['vector_20ms_peak_N'] for i in both]
            result.append(dict(suite=suite, mode=mode, pairs=len(shared), both_native=len(both),
                               native=sum(s['native'] for s in scores), dual=sum(s['dual'] for s in scores),
                               instantaneous=sum(instantaneous(s) for s in scores),
                               median_N=median(peaks) if peaks else None))
    return result


def report(directory=None, *, complete=False, regenerate=False, early=False):
    seed, modes = (EARLY_SEED, EARLY_MODES) if early else (SEED, MODES)
    directory = directory or (EARLY_DIR if early else DIRECTORY)
    rows = {}
    for index, suite, mode, stem in cases(modes):
        path = directory / (stem + '.json')
        if not path.exists():
            if complete:
                raise ValueError(f'Missing dual-force trial: {stem}')
            continue
        row = json.loads(path.read_text())
        if any(row[key] != value for key, value in config(index, suite, mode, seed).items()):
            raise ValueError('Mismatched controller')
        if regenerate:
            from coforobo.night.night_trial import condition
            scene, impulse = condition(seed, index, suite)
            if (scene.tolist(), impulse) != (row['scene'], row['push']):
                raise ValueError('Wrong dual-force reset')
        if verdict(row, path.with_suffix('.npz')) != row['score']:
            raise ValueError('Wrong dual-force verdict')
        rows[index, suite, mode] = row
    if rows:
        verify(rows)
    return dict(observed=len(rows), planned=len(list(cases(modes))), table=paired(rows, modes))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--report', action='store_true')
    p.add_argument('--verify', action='store_true')
    p.add_argument('--directory', type=Path)
    p.add_argument('--early', action='store_true', help='New seed, 1 mm observer vs 1.4 mm earlier onset')
    p.add_argument('--first-pair', action='store_true', help='Repeat only the early-demo pair in a new directory')
    p.add_argument('--trial')
    p.add_argument('--until', type=int)
    args = p.parse_args()
    seed, modes = (EARLY_SEED, EARLY_MODES) if args.early else (SEED, MODES)
    folder = (args.directory or (EARLY_DIR if args.early else DIRECTORY)).resolve()
    if args.first_pair and (not args.early or args.trial or args.verify or args.report or not args.directory
                            or (folder.exists() and any(folder.iterdir()))):
        p.error('--first-pair requires --early and an empty --directory')
    if args.trial:
        index, suite, mode = {stem: (i, s, m) for i, s, m, stem in cases(modes)}[args.trial]
        dest = folder / (args.trial+'.npz')
        row = measure(index, suite, mode, dest, seed)
        row['score'] = verdict(row, dest)
        print(json.dumps(row, allow_nan=False))
        return
    if not (args.verify or args.report):
        folder.mkdir(parents=True, exist_ok=True)
        for index, suite, _, stem in cases(modes):
            if args.first_pair and (index != 0 or suite != 'push'):
                break
            if ((args.until and time.time() >= args.until-300) or (args.until and (NIGHT / 'STOP').exists())
                    or (folder / 'STOP').exists()):
                break
            target = folder / (stem+'.json')
            if target.exists():
                continue
            cmd = [sys.executable, '-u', '-m', 'coforobo.night.dual_load', '--directory', str(folder), '--trial', stem]
            if args.early:
                cmd.append('--early')
            print(stamp(time.time()), 'start', stem, flush=True)
            proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, timeout=300, cwd=ROOT)
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            atomic(target, json.dumps(row, indent=2, allow_nan=False))
            print(stamp(time.time()), 'native', row['score']['native'], 'dual', row['score']['dual'],
                  row['score'].get('fork', {}).get('vector_20ms_peak_N'), row.get('failure', ''), flush=True)
    print(report(folder, complete=args.verify, regenerate=args.verify, early=args.early))


if __name__ == '__main__':
    main()
