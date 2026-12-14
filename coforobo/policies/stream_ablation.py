"""Paired physical trials isolating the causal effect of the GRU's *new* stereo pixels.

Each reset first runs a no-push control. On the pushed counterfactual only the
GRU sees those control crops. DINO and the servo still receive live inputs.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from coforobo.world.grind import CycleError
from coforobo.perception.head_camera import ROWS, COLS
from coforobo.night.night_shift import NIGHT, atomic
from coforobo.night.night_trial import condition
from coforobo.world.pickup import SCENE
from coforobo.policies.run_dino import episode
from coforobo.policies.run_stream import StreamingActor


class SensorExperiment(StreamingActor):
    def __init__(self, path, replacement=None):
        super().__init__(path)
        self.replacement = replacement
        self.observed = []
        self.used = []
        self.arm = []

    def residual_pixels(self, rgb):
        observed = super().residual_pixels(rgb)
        index = len(self.observed)
        self.observed.append(observed)
        if self.replacement is not None:
            if not len(self.replacement):
                raise RuntimeError('No control observations for counterfactual')
            # If encoder lock occurs one decision later, hold the last sample.
            pixels = self.replacement[min(index, len(self.replacement)-1)]
        else:
            pixels = observed
        self.used.append(pixels)
        return pixels

    def act(self, rgb, encoders):
        commands, weights, score = super().act(rgb, encoders)
        self.arm.append(commands[:, 17:24].copy())
        return commands, weights, score


class SharedStart:
    """Use identical reset and first scan RGB for the three conditions.

    Repeated EGL renders can differ by single-pixel rounding. The first two
    captures are always at 0 and 1200 ms, before *any* possible push. Record
    both from the control, verify close agreement before reusing them. After
    the initial scan DINO always sees the live simulation.
    """
    def __init__(self):
        self.frames = []

    def sensor(self):
        cursor = 0

        def observe(rgb):
            nonlocal cursor
            index = cursor
            cursor += 1
            if index >= 2:
                return rgb
            if index == len(self.frames):
                self.frames.append(rgb.copy())
            if np.mean(np.abs(rgb.astype(np.float32) - self.frames[index])) > .1:
                raise RuntimeError('Initial views do not match')
            return self.frames[index].copy()
        return observe


def run_one(model, renderer, scene, impulse, checkpoint, shared, replacement=None):
    actor = SensorExperiment(checkpoint, replacement)
    row = dict(push=impulse)
    try:
        row.update(episode(model, renderer, scene, actor=actor, push=impulse,
                           ablation=shared.sensor(), telemetry=row))
    except (CycleError, ValueError) as error:
        row['failure'] = str(error)
    if not actor.used:
        raise RuntimeError('No feedback observations; cannot compare')
    log = actor.diagnostics()
    ids = np.flatnonzero(log['stream_active'])
    row.update(active_ms=int(100*ids[0]) if len(ids) else None, samples=len(actor.used))
    return row, dict(crops=np.stack(actor.observed), used=np.stack(actor.used),
                     arm=np.vstack(actor.arm), **log)


def contrast(traces, impulse):
    control, live, sham = (traces[k] for k in ('control', 'live', 'sham'))
    n = min(len(live['arm']), len(sham['arm']))
    # The arm commands preceding the impulse must agree across both pushed
    # trials, including the first scan. No fixture or encoder substitution.
    error = np.abs(live['arm'][:n]-sham['arm'][:n]).max(1)
    if not len(error) or error[:impulse[0]].max() > 1e-6:
        raise ValueError('Pre-push controls differ')
    if not np.array_equal(live['crops'], live['used']):
        raise ValueError('Live camera stream was altered')
    expected = control['crops'][np.arange(len(sham['used'])).clip(max=len(control['crops'])-1)]
    if not np.array_equal(expected, sham['used']):
        raise ValueError('Substitution did not match control recording')
    if not np.array_equal(live['used'][0], sham['used'][0]):
        raise ValueError('Initial scans differ')
    changed = np.flatnonzero(error > .0001)
    return dict(first_difference_ms=int(changed[0]) if len(changed) else None,
                max_arm_delta_rad=float(error.max()),
                altered_frames=int((sham['crops'] != sham['used']).any((1, 2, 3)).sum()))


def experiment(method, seed, index, directory):
    scene, impulse = condition(seed, index, 'push')
    model = mj.MjModel.from_xml_path(str(SCENE))
    model.body('grinder').pos[:2] += scene[3:]
    result = dict(scene=scene.tolist(), method=method, seed=seed, index=index)
    traces = {}
    shared = SharedStart()
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        for variant in ('control', 'live', 'sham'):
            push = None if variant == 'control' else impulse
            substitute = traces['control']['crops'] if variant == 'sham' else None
            row, trace = run_one(model, renderer, scene, push, NIGHT / (method+'.pt'),
                                 shared, substitute)
            result[variant] = row
            traces[variant] = trace
            print(index, variant, row.get('failure', 'pass'), row['active_ms'], flush=True)
    payload = {f'{variant}_{k}': v for variant, data in traces.items() for k, v in data.items()}
    np.savez_compressed(directory / f'{index:02}.npz', shared_rgb=shared.frames, **payload)
    result.update(contrast(traces, impulse))
    atomic(directory / f'{index:02}.json', json.dumps(result, indent=2, allow_nan=False))


def verify(directory):
    rows = []
    for path in sorted(directory.glob('*.json')):
        row = json.loads(path.read_text())
        with np.load(path.with_suffix('.npz')) as archive:
            traces = {variant: {k.removeprefix(variant+'_'): archive[k] for k in archive.files
                                if k.startswith(variant+'_')} for variant in ('control', 'live', 'sham')}
        if row['live']['push'] != row['sham']['push'] or row['control']['push'] is not None:
            raise ValueError('Not a matched ablation')
        expected = contrast(traces, row['live']['push'])
        if any(row[k] != value for k, value in expected.items()):
            raise ValueError('Mismatch in archived contrast')
        rows.append(row)
    if not rows:
        raise ValueError('No completed contrasts')
    for variant in ('control', 'live', 'sham'):
        print(variant, sum('failure' not in row[variant] for row in rows), '/', len(rows))
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int, default=4287)
    p.add_argument('--count', type=int, default=6)
    p.add_argument('--method', default='stream_v1')
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    if not 1 <= args.count <= 12 or Path(args.method).name != args.method:
        p.error('Choose a simple method name and 1 to 12 cases')
    torch.set_num_threads(1)
    folder = NIGHT / f'ablation_{args.method}_{args.seed}'
    if not args.verify:
        folder.mkdir(exist_ok=True, parents=True)
        for i in range(args.count):
            if (NIGHT / 'STOP').exists():
                break
            if not (folder / f'{i:02}.json').exists():
                experiment(args.method, args.seed, i, folder)
    verify(folder)
