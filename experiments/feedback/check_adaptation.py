"""Read-only grouped audit of the equipment-motion and hand-delay experiments."""
import argparse
import json
from pathlib import Path

import numpy as np

from coforobo.night.audit_stream import require
from experiments.feedback.audit_feedback import assess
from experiments.common.barista import condition
from experiments.feedback.moving import Translation
from experiments.common.policy import OUT


def inspect(folder, seed, index, mode, motion=None):
    row = json.loads((folder/'result.json').read_text())
    suite = 'push' if mode == 'combined' else 'stationary'
    expected, push = condition(seed, index, suite)
    require(row['seed'] == seed and row['index'] == index and row['suite'] == suite
            and row['push'] == push and row['fusion'], 'Wrong trial')
    metrics = assess(folder)
    with np.load(folder/'world.npz') as w:
        grip = w['grip_n'].min(1) > .5
        n = len(grip)
        details = dict(task=metrics['task_success'], dose=metrics['dose'], review=metrics['contact']['review'],
                       button_mm=metrics['travel_mm'], reason=row.get('failure'))
        if push is not None:
            np.testing.assert_array_equal(w['disturbance'], push)
            details['tool'] = metrics['adaptation']
        if motion is not None:
            path = motion.path(expected)
            expected[3:] = path[0]
            np.testing.assert_array_equal(w['station_xy'], path[:n])
            end = motion.start+motion.duration
            require(n > end and grip[motion.start:end].all(), 'Not grasped during station movement')
            require(not (w['fork_n'][:end] > .25).any() and not (w['pad_n'][:end] > .2).any(),
                    'Station moved during contact')
            require(('station_vision' in w) == (mode != 'original'), 'Mismatched policy')
            ticks = np.flatnonzero(w['station_vision'][:, 3]) if 'station_vision' in w else []
            update = int(ticks[0])*100 if len(ticks) else None
            require(row['station']['update_ms'] == update, 'Wrong visual update time')
            details.update(motion_mm=float((path[-1, 0]-path[0, 0])*1000), update_ms=update,
                           max_alignment_error_mm=metrics.get('max_alignment_error_mm'))
        if motion is None or mode == 'combined':
            require(('hand_fault_ms' in w) == (mode != 'clean'), 'Missing fault/control distinction')
            require(('waiting' in w) == (mode != 'original'), 'Mismatched tactile mode')
            if 'hand_fault_ms' in w:
                np.testing.assert_array_equal(w['hand_fault_ms'], [4700, 5460])
                ctrl = w['ctrl'][:, 24:31]
                require(n > 5460 and (ctrl[4700:5460] == ctrl[4699]).all(), 'Incorrect hand fault')
            if 'waiting' in w:
                wait = w['waiting']
                require(wait.sum()*100 == row['wait_ms'], 'Wrong tactile acknowledgement delay')
                details.update(wait_ms=row['wait_ms'])
                if wait.any():
                    start, end = 100*int(wait.argmax()), 100*(int(np.flatnonzero(wait)[-1])+1)
                    with np.load(folder/'telemetry.npz') as t:
                        target = t['desired']
                        require((target[start:end] == target[start-1]).all(), 'Lift requested before contact')
                        touch = t['touch'][end-40:end, 0, :21].reshape(-1, 3, 7).sum(2)
                        require((touch > .5).all(), 'Missing tactile confirmation')
        np.testing.assert_array_equal(row['scene'], expected)
        np.testing.assert_array_equal(w['truth'], expected)
    return details


def check(station, hand, station_seed, hand_seed, count):
    equipment = []
    for i in range(count):
        group = {}
        for mode in ('original', 'live', 'static'):
            motion = Translation(1 if i % 2 == 0 else -1, mode != 'static')
            group[mode] = inspect(station/f'{i:02d}_{mode}', station_seed, i, mode, motion)
        equipment.append(group)
    tactile = {key: inspect(hand/key, hand_seed, 0, key) for key in ('original', 'tactile', 'clean')}
    return dict(station=equipment, hand=tactile)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--station', type=Path, default=OUT/'station_652017')
    parser.add_argument('--station-seed', type=int, default=652017)
    parser.add_argument('--count', type=int, default=2)
    parser.add_argument('--hand', type=Path, default=OUT/'grip_608131')
    parser.add_argument('--hand-seed', type=int, default=608131)
    parser.add_argument('--combined', type=Path)
    parser.add_argument('--combined-seed', type=int, default=714825)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = check(args.station, args.hand, args.station_seed, args.hand_seed, args.count)
    if args.combined:
        results['combined'] = [inspect(args.combined/f'{i:02d}', args.combined_seed, i, 'combined',
                                       Translation(1 if i % 2 == 0 else -1, True, start=5750))
                               for i in range(args.count)]
    body = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as out:
            out.write(body)
    print(body)
