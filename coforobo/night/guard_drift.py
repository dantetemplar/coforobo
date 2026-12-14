"""Offline crossover for a non-repeatable Warp lift. No counterfactual physics.

Re-render the two real sensor histories in the pinned WBC environment. Replay
all eight choices of source for encoder, coarse image and residual image streams
with a fresh network state for each. No changes to the online policies.
"""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np

from coforobo.night.audit_warp import load, require
from coforobo.night.guard_check import ARCHIVE, BASE
from coforobo.policies.reconstruct_warp import render, replay

CASES = tuple(product(range(2), repeat=3))  # joints, DINO image, GRU image


def inputs():
    logs = [load(d / '03_push_stream_v1.npz') for d in (BASE, ARCHIVE)]
    for key in ('scene', 'disturbance', 'dt'):
        np.testing.assert_array_equal(logs[0][key], logs[1][key])
    require(float(logs[1]['dt']) == .02 and len(logs[1]['actions']) == 335, 'Expected a 6.7 s lift')
    for key in ('image_ms', 'actions', 'qpos_before', 'basket_xyz', 'stream_active', 'stream_locked', 'action_keys'):
        logs[0][key] = logs[0][key][:len(logs[1][key])]
    for key in ('image_ms', 'stream_active', 'stream_locked', 'action_keys'):
        np.testing.assert_array_equal(logs[0][key], logs[1][key])
    return logs


def save(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as f:
        np.savez_compressed(f, **arrays)


def generate(logs, path):
    rendered = [render(log) for log in logs]
    save(path, rgb=np.stack([r['rgb'] for r in rendered]), image_ms=logs[0]['image_ms'],
         renderer=rendered[0]['renderer'])


def run(logs, path, output):
    import torch
    torch.set_num_threads(1)
    views = load(path)
    times = logs[0]['image_ms']
    np.testing.assert_array_equal(times, views['image_ms'])
    frames = views['rgb']
    require(frames.shape == (2, len(times), 2, 448, 544, 3) and frames.dtype == np.uint8,
            'Unexpected input frames')
    records = []
    for j, coarse, residual in CASES:
        controls, telemetry = replay(logs[j]['qpos_before'][:, 7:52], frames[coarse], times,
                                     'stream_v1', residual_frames=frames[residual])
        for key in ('image_ms', 'stream_active', 'stream_locked', 'action_keys'):
            np.testing.assert_array_equal(logs[0][key], telemetry[key], err_msg=key)
        records.append(controls)
    save(output, controls=records, sources=CASES, image_ms=times, renderer=views['renderer'])


def difference(a, b):
    delta = (a.astype(float)-b)*1000
    require(delta.shape == (335, 45) and np.isfinite(delta).all(), 'Bad command trace')
    return dict(peak_mrad=float(abs(delta).max()), rms_mrad=float(np.sqrt(np.mean(delta**2))))


def analyze(logs, path):
    record = load(path)
    np.testing.assert_array_equal(CASES, record['sources'])
    np.testing.assert_array_equal(logs[0]['image_ms'], record['image_ms'])
    commands = record['controls']
    require(commands.shape == (8, 335, 45), 'Incomplete crossover')
    direct = [difference(logs[i]['actions'], commands[7*i]) for i in (0, 1)]
    reference = difference(logs[0]['actions'], logs[1]['actions'])
    contrasts = []
    for bit, channel in enumerate(('joints', 'dino', 'gru')):
        # Include all four settings of the other two streams; no selection
        # of the pairing that happened to have the strongest effect.
        differences = []
        for k, source in enumerate(CASES):
            if source[bit] == 0:
                other = list(source)
                other[bit] = 1
                differences.append(difference(commands[k], commands[CASES.index(tuple(other))]))
        peaks = [row['peak_mrad'] for row in differences]
        contrasts.append(dict(channel=channel, min_peak_mrad=min(peaks), max_peak_mrad=max(peaks),
                              comparisons=differences))
    step = int(logs[0]['disturbance'][0]/20)
    mm = np.linalg.norm(logs[0]['basket_xyz'].astype(float)-logs[1]['basket_xyz'], axis=1)*1000
    return dict(steps=335, images=len(record['image_ms']), renderer=str(record['renderer']),
                original=reference, same_inputs=direct, reconstructed=difference(commands[0], commands[7]),
                contrasts=contrasts, max_position_delta_mm=float(mm.max()),
                before_push_delta_mm=float(mm[:step].max()))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--views', type=Path, default=Path('out/probe_views.npz'))
    p.add_argument('--output', type=Path, default=Path('out/probe_controls.npz'))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--render', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = p.parse_args()
    logs = inputs()
    if args.render:
        generate(logs, args.views)
        print(args.views)
    else:
        if args.run:
            run(logs, args.views, args.output)
        print(json.dumps(analyze(logs, args.output), indent=2, allow_nan=False))
