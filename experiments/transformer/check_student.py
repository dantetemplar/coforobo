"""Independent physical scoring and matched ablations for the frozen BC policy."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from coforobo.night.audit_stream import require
from experiments.common.barista import assess, condition
from experiments.transformer.run_student import FOLDER, challenge, stress


def verify(folder, seed, index, mode, varied, models, *, policy='student'):
    row = json.loads((folder/'result.json').read_text())
    require(row['models'] == models and row['policy'] == policy, 'Different network weights')
    require(row['ablation'] == (mode if mode.startswith('no_') else None), 'Incorrect ablation')
    clean = mode == 'clean'
    run = 'stationary' if clean else 'push'
    pose, push = condition(seed, index, run)
    fixture, fault = stress(seed, index, clean, varied)
    if mode == 'xy':
        fixture = challenge(seed, index)
    no_fixture = policy == 'joint_ppo' and clean
    path = np.tile(pose[3:], (28200, 1)) if no_fixture else fixture.path(pose)
    pose[3:] = path[0]
    require(row['seed'] == seed and row['index'] == index and row['suite'] == run and row['push'] == push,
            'Different stimulus')
    np.testing.assert_array_equal(pose, row['scene'])
    with np.load(folder/'world.npz', allow_pickle=False) as archive:
        log = {k: archive[k] for k in archive.files if k != 'rgb'}
    n = len(log['ctrl'])
    np.testing.assert_array_equal(log['truth'], pose)
    if no_fixture:
        require('station_xy' not in log and 'station' not in row, 'Unexpected fixture motion')
    else:
        np.testing.assert_array_equal(log['station_xy'], path[:n])
    require(str(log['policy']) == policy and 'station_vision' not in log, 'Unexpected policy trace')
    if fault:
        np.testing.assert_array_equal(push, log['disturbance'])
        np.testing.assert_array_equal(log['hand_fault_ms'], [fault.start, fault.end])
        if n > fault.start:
            fingers = log['ctrl'][:, 24:31]
            require((fingers[fault.start:fault.end] == fingers[fault.start-1]).all(), 'Missing actuator delay')
    else:
        require('disturbance' not in log and 'hand_fault_ms' not in log, 'Unexpected fault')
    held = log['waiting']
    require(len(held) == len(log['motor_codes']) and np.isfinite(log['motor_codes']).all(), 'Bad motor trace')
    if policy in ('transformer', 'joint_ppo'):
        require(log['attention'].shape == (len(held), 128), 'Invalid transformer trace')
        queries = (~held) & ((np.cumsum(~held)-(~held).astype(int)) % 6 == 0)
        np.testing.assert_array_equal(log['motor_query'], queries)
    if mode == 'no_hold':
        require(not held.any(), 'Unexpected hold')
    else:
        np.testing.assert_array_equal(held, log['hand_probability'] > .5)
    np.testing.assert_array_equal(log['image_ms'], np.arange(len(log['image_ms']))*100)
    checked = assess(log, pose, push, vectors=log['force_vectors'])
    require(checked['task_success'] == row['task_success'] and checked['contact'] == row['contact'], 'Wrong score')
    if checked['task_success']:
        require(len(held) == len(log['image_ms']) == 282, 'Short action sequence')
    with np.load(folder/'telemetry.npz', allow_pickle=False) as a:
        desired = a['desired']
        for k in np.flatnonzero(held):
            require(k > 0 and (desired[100*k:100*(k+1)] == desired[100*k-1]).all(), 'Not a held command')
    return dict(seed=seed, index=index, mode=mode, task=checked['task_success'],
                steps=n, dose=checked['dose'], wait_ms=int(held.sum())*100, review=checked['contact']['review'],
                lift_mm=checked['lift_mm'], button_mm=checked['travel_mm'],
                max_alignment_mm=checked.get('max_alignment_error_mm'),
                tool_slide_mm=checked['adaptation'].get('shift_mm'), fault=row.get('hand_fault_ms'),
                station_start_ms=row.get('station', {}).get('move_start_ms'),
                station_shift_mm=(1000*(path[-1]-path[0])).tolist(), failure=row.get('failure'))


def check(root, *, xy=False):
    weights = {head: hashlib.sha256((root/(head+'.pt')).read_bytes()).hexdigest()
               for head in ('visual', 'pickup', 'hand')}
    result = dict(models=weights)
    for split, seed in [('dev', 180643), ('test', 526333)]:
        modes = ['clean', 'combined']
        if split == 'test':
            modes.extend(['no_hold', 'no_visual_update'])
            if xy:
                modes.append('no_pickup_update')
        rows = [verify(root/('pickup_test' if mode == 'no_pickup_update' else split)/f'{i:02d}_{mode}',
                       seed, i, mode, split == 'test', weights)
                for i in range(2) for mode in modes]
        scores = {mode: sum(r['task'] for r in rows if r['mode'] == mode) for mode in modes}
        result[split] = dict(pairs=2, success=scores, rows=rows)
        print(split, scores, flush=True)
    if xy:
        rows = [verify(root/'xy'/f'{i:02d}_xy', 489351, i, 'xy', True, weights) for i in range(8)]
        result['xy'] = dict(success=sum(r['task'] for r in rows), rows=rows)
        print('xy', result['xy']['success'], '/', len(rows))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=FOLDER)
    p.add_argument('--output', type=Path)
    p.add_argument('--xy', action='store_true')
    args = p.parse_args()
    result = check(args.root, xy=args.xy)
    if args.output:
        with args.output.open('x') as out:
            json.dump(result, out, indent=2, allow_nan=False)
