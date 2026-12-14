"""Physical stress tests of the head, forearms, torso and free tool against quiet controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from experiments.common.disturb import RobotPush, balance, recorded_push
from experiments.common.feedback_trial import trial
from experiments.ppo.joint_policy import load_actor
from experiments.ppo.train_joint import BASE, DEFAULT
from experiments.common.replay_sensors import scene

MODES = ('torso', 'both', 'tool', 'quiet')
UPPER = ('head', 'left_arm', 'right_arm', 'quiet')


def pulses(index, mode):
    if mode in UPPER and mode != 'quiet':
        return RobotPush(6520, 100, -12., 0., mode), None
    if mode not in MODES:
        raise ValueError('Unknown disturbance')
    fx, fy, x, y, duration = [(0., 42., 3.8, -5.3, 50), (-55., 0., 8.9, -5.8, 60)][index]
    body = RobotPush(6520, 100, fx, fy) if mode in ('torso', 'both') else None
    tool = (6520, duration, x, y) if mode in ('tool', 'both') else None
    return body, tool


def run(case):
    directory, index, mode, checkpoint = case
    torch.set_num_threads(1)
    policy = load_actor(BASE, DEFAULT/'policy_0006.pt')
    body, tool = pulses(index, mode)
    stem = f'{index:02d}_{mode}'
    extra = {}
    if checkpoint:
        from experiments.feedback.reflex import Reflex
        extra['reflex'] = Reflex.load(checkpoint)
    if body:
        extra['torso_push' if body.target == 'torso' else 'robot_push'] = body
    trial((directory, 0, 'reset', True, stem), seed=582810+index, student=policy,
          air_impulse=tool, **extra)
    dest = directory/stem
    result = json.loads((dest/'result.json').read_text())
    with np.load(dest/'world.npz') as w:
        stats = balance(scene(), w['qpos'], 6520, 100)
        i = 6519
        stats['free_before'] = bool(len(w['qpos']) > i and w['grip_n'][i].min() > .5
                                    and w['mat_n'][i] < .1 and w['fork_n'][i] < .25
                                    and w['basket_xyz'][i, 2]-w['basket_xyz'][0, 2] > .11)
        if body:
            saved, forces = recorded_push(w)
            if saved != body:
                raise ValueError('Wrong disturbance')
            expected = np.zeros((result['samples'], 6))
            expected[body.start:body.start+body.duration, :2] = body.fx, body.fy
            np.testing.assert_array_equal(forces, expected)
            stats['applied_Ns'] = float(np.linalg.norm(forces[:, :3].sum(0))*.001)
    with (dest/'balance.json').open('x') as out:
        json.dump(stats, out, indent=2, allow_nan=False)
    print(stem, result['task_success'], result['samples'], result.get('failure'), stats, flush=True)


def compare_upper(directory):
    """Offline link COM separation vs time-matched quiet; never extend a partial record."""
    model = scene()
    data = mj.MjData(model)
    results = {}
    with np.load(directory/'00_quiet/world.npz') as quiet:
        control, truth = quiet['qpos'], quiet['truth']
        if recorded_push(quiet)[0] is not None:
            raise ValueError('Expected quiet control')
    for mode in UPPER:
        folder = directory/f'00_{mode}'
        row = json.loads((folder/'result.json').read_text())
        entry = results[mode] = dict(success=row['task_success'], samples=row['samples'], dose=row['dose'])
        with np.load(folder/'world.npz') as w:
            np.testing.assert_array_equal(w['truth'], truth)
            body, _ = recorded_push(w)
            if body != pulses(0, mode)[0] or 'air_impulse' in w or 'disturbance' in w:
                raise ValueError('Unmatched conditions')
            if not body:
                continue
            q = w['qpos']
        start = body.start
        stop = min(start+1001, len(q), len(control))
        entry.update(link=body.link, observed_ms=max(0, stop-start-1))
        if stop <= start:
            continue
        positions = []
        for track in (q, control):
            series = []
            for pose in track[start-50:stop]:
                data.qpos[:] = pose
                mj.mj_kinematics(model, data)
                mj.mj_comPos(model, data)
                series.append(data.body(body.link).xipos.copy())
            positions.append(np.stack(series))
        diff = 1000*np.linalg.norm(positions[0]-positions[1], axis=1)
        entry.update(pre_max_mm=float(diff[:50].max()), peak_mm=float(diff[50:].max()),
                     peak_after_ms=int(diff[50:].argmax()), last_mm=float(diff[-1]))
    with (directory/'comparison.json').open('x') as out:
        json.dump(results, out, indent=2, allow_nan=False)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reflex', type=Path)
    parser.add_argument('--workers', type=int, default=4, choices=range(1, 5))
    parser.add_argument('--upper', action='store_true', help='Same force on head or either forearm, plus quiet control')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    modes, count = (UPPER, 1) if args.upper else (MODES, 2)
    jobs = [(args.output, i, mode, args.reflex) for mode in modes for i in range(count)]
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        list(pool.map(run, jobs))
    if args.upper:
        print(compare_upper(args.output))
