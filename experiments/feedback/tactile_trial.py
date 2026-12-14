"""Paired live 1 kHz MuJoCo trials, differing only in Dex3 feedback enablement."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from experiments.common.dex3 import Dex3Skin
from experiments.common.policy import EARLY, OUT
from experiments.feedback.touch import TouchPolicy

SEED = 48362
FOLDER = OUT / f'tactile_{SEED}'


def cases():
    for i in range(4):
        for suite in (('push', 'stationary') if i % 2 == 0 else ('push',)):
            for enabled in (False, True):
                yield i, suite, enabled, f"{i:02d}_{suite}_{'touch' if enabled else 'control'}"


def run(job):
    import mujoco as mj
    import torch
    from coforobo.night.force_audit import ForceTrace
    from coforobo.world.grind import CycleError
    from coforobo.world.h2_servo import Servo
    from coforobo.perception.head_camera import ROWS, COLS
    from coforobo.night.night_trial import condition
    from coforobo.policies.run_dino import episode
    from coforobo.policies.run_policy import Referee
    from coforobo.policies.run_stream import create_actor

    torch.set_num_threads(1)
    folder, index, suite, enabled, stem = job
    scene, push = condition(SEED, index, suite)
    trace = ForceTrace()
    model = trace.model
    model.body('grinder').pos[:2] += scene[3:]
    skin = Dex3Skin(model)
    sample = np.zeros((2, 33))
    controller = TouchPolicy(lambda: sample, enabled)
    relief = []

    class Metered(Referee):
        def step(self, t, target):
            super().step(t, target)
            # The input for the NEXT action. Current state/target and referee
            # observations are deliberately absent from the sensor interface.
            sample[:] = skin.sample(self.cycle.data)
            row = self.cycle.trace
            trace.sample(self.cycle.data, row['fork_n'][-1], row['pad_n'][-1])
            relief.append(self.cycle.servo.relief*1000)

    def servo(robot):
        return Servo(robot, relief_mm=EARLY.cap_mm, observer=controller)

    row = dict(seed=SEED, index=index, suite=suite, scene=scene.tolist(), push=push, enabled=enabled)
    actor = create_actor('stream_v1')
    capture = (index == 0 and suite == 'push')
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        try:
            row.update(episode(model, renderer, scene, actor=actor, telemetry=row, push=push,
                               save=capture, output=folder/(stem+'.episode.npz'),
                               referee_type=Metered, servo_factory=servo))
        except (CycleError, ValueError, RuntimeError) as error:
            if isinstance(error, RuntimeError) and not isinstance(error, CycleError) and not str(error).startswith('Excess tactile'):
                raise
            row['failure'] = str(error)
    if 'failure' not in row:
        row['loads'] = trace.summary()
    row['dual'] = 'failure' not in row and all(row['loads'][c]['over_limit_ms'] == 0 for c in ('fork', 'button'))
    records = controller.arrays()
    with (folder/(stem+'.hand.npz')).open('xb') as f:
        np.savez_compressed(f, **records, relief_mm=relief, vectors=trace.measured, normal=trace.normal)
    first = np.flatnonzero(records['requests'][:, 1] > records['requests'][:, 0])
    row['first_adjustment_ms'] = int(first[0]) if first.size else None
    row['active_channels'] = (records['cells_N'] > 0).any(0).sum(axis=1).tolist()
    with (folder/(stem+'.json')).open('x') as out:
        json.dump(row, out, indent=2, allow_nan=False)
    return stem, row['dual'], row.get('failure'), row['active_channels'], row['first_adjustment_ms']


def verify(folder):
    from coforobo.night.force_audit import CONTACTS, describe
    from coforobo.night.night_trial import condition
    from experiments.feedback.touch import replay
    rows = []
    for i, suite, enabled, stem in cases():
        row = json.loads((folder/(stem+'.json')).read_text())
        scene, push = condition(SEED, i, suite)
        if (row['seed'], row['index'], row['suite'], row['scene'], row['push'], row['enabled']) != (
                SEED, i, suite, scene.tolist(), push, enabled):
            raise ValueError(f'Wrong reset or condition: {stem}')
        with np.load(folder/(stem+'.hand.npz'), allow_pickle=False) as data:
            if bool(data['tactile']) != enabled:
                raise ValueError('Wrong feedback mode')
            if 'failure' in row:
                if row['dual']:
                    raise ValueError('Refusal counted as success')
            else:
                if (len(data['cells_N']) != 28200 or row['dose'] != 1 or row['lift_mm'] <= 110 or
                        not 4 <= row['travel_mm'] <= 8 or row['hold_spread_mm'] > 6):
                    raise ValueError('Incomplete cycle')
                replay(data, data['relief_mm'])
                dual = True
                for channel, (name, _, _, limit) in enumerate(CONTACTS):
                    metrics = describe(data['normal'][:, channel], data['vectors'][:, channel], limit)
                    if metrics != row['loads'][name] or metrics['normal_peak_N'] > limit:
                        raise ValueError('Inconsistent load measurements')
                    dual &= metrics['over_limit_ms'] == 0
                if row['dual'] != dual:
                    raise ValueError('Incorrect dual verdict')
        rows.append(row)
    for suite in ('push', 'stationary'):
        for enabled in (False, True):
            group = [r for r in rows if r['suite'] == suite and r['enabled'] == enabled]
            print(suite, 'touch' if enabled else 'control', 'native', sum('failure' not in r for r in group),
                  'dual', sum(r['dual'] for r in group), 'out of', len(group))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=FOLDER)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if not args.verify:
        args.folder.mkdir(parents=True, exist_ok=False)
        with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
            for outcome in pool.map(run, [(args.folder, *case) for case in cases()]):
                print(outcome, flush=True)
    verify(args.folder)
