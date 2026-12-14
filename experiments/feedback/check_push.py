"""Check paired pushes, sensor-only reflex actions and balance against a no-push control."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.night.audit_stream import require
from experiments.common.appearance import check_exposures
from experiments.feedback.audit_feedback import assess
from experiments.common.demo import reset_scene
from experiments.common.disturb import balance
from experiments.feedback.push_study import MODES, pulses
from experiments.feedback.reflex import Reflex, LIMIT, PERIOD
from experiments.common.replay_sensors import scene


def relative_motion(model, observed, quiet, start=6520):
    # Compare world torso axes to a time-matched, unforced physical control,
    # not to a presumed perfectly vertical pose. No padding after refusals.
    n = min(len(observed), len(quiet), start+2101)
    if n <= start:
        return None
    d = mj.MjData(model)
    torso = model.body('torso_link').id
    def axes(track):
        rows = []
        for q in track[start-50:n]:
            d.qpos[:] = q
            mj.mj_kinematics(model, d)
            rows.append(d.xmat[torso].reshape(3, 3)[:, 2].copy())
        return np.stack(rows)
    dot = (axes(observed)*axes(quiet)).sum(1)
    angle = np.degrees(np.arccos(dot.clip(-1., 1.)))
    return dict(pre_max_deg=float(angle[:50].max()), peak_deg=float(angle[50:].max()),
                end_deg=float(angle[-1]), duration_ms=n-start-1)


def check(root):
    model = scene()
    result = {}
    models = None
    for variant in ('base', 'fast'):
        rows = {}
        for index in range(2):
            with np.load(root/variant/f'{index:02d}_quiet/world.npz') as quiet:
                reference = quiet['qpos']
            for mode in MODES:
                name = f'{index:02d}_{mode}'
                path = root/variant/name
                row = json.loads((path/'result.json').read_text())
                metrics = assess(path)
                push, tool = pulses(index, mode)
                if models is None:
                    models = row['models']
                require(row['models'] == models and row['policy'] == 'joint_ppo', 'Changed base policy')
                require(row['seed'] == 582810+index and not row['push'], 'Wrong trial')
                with np.load(path/'world.npz') as w:
                    log = {k: w[k] for k in ('image_ms', 'image_fill', 'appearance', 'dt', 'dose')}
                    log['rgb'] = w['rgb']
                    check_exposures(log)
                    del log['rgb']
                    np.testing.assert_array_equal(w['truth'], reset_scene(row['seed']))
                    qpos = w['qpos']
                    n = len(qpos)
                    require('disturbance' not in w and 'station_xy' not in w and 'hand_fault_ms' not in w,
                            'Unexpected additional disturbance')
                    require(('air_impulse' in w) == (tool is not None), 'Wrong tool condition')
                    require(('torso_push' in w) == (push is not None), 'Wrong robot condition')
                    if tool:
                        np.testing.assert_array_equal(w['air_impulse'], tool)
                    b = balance(model, qpos, 6520, 100)
                    if push:
                        np.testing.assert_array_equal(w['torso_push'], push.array())
                        expected = np.zeros((n, 6))
                        expected[push.start:push.start+push.duration, :2] = [push.fx, push.fy]
                        np.testing.assert_array_equal(w['torso_force'], expected)
                        b['applied_Ns'] = float(np.linalg.norm(expected[:, :3].sum(0))*.001)
                    b['free_before'] = bool(n > 6519 and w['grip_n'][6519].min() > .5 and w['mat_n'][6519] < .1
                                            and w['fork_n'][6519] < .25 and qpos[6519, 55]-qpos[0, 55] > .11)
                    require(b == json.loads((path/'balance.json').read_text()), 'Incorrect balance diagnostics')
                    b['vs_quiet'] = relative_motion(model, qpos, reference)
                    require(('reflex_actions' in w) == (variant == 'fast'), 'Wrong reflex mode')
                    if variant == 'fast':
                        reflex = Reflex.load(root/'fast.npz')
                        require(reflex.digest == row['reflex_sha256'], 'Wrong fast weights')
                        with np.load(path/'telemetry.npz') as t:
                            imu, cells = t['imu'], t['touch']
                        decisions = np.stack([reflex.update(cells[i, 0], imu[i]).copy()
                                              for i in range(0, len(imu), PERIOD)])
                        np.testing.assert_array_equal(w['reflex_actions'], decisions)
                        require((abs(decisions) <= LIMIT).all(), 'Reflex exceeded actuator correction budget')
                        b['updates'] = len(decisions)
                rows[name] = dict(success=metrics['task_success'], dose=metrics['dose'], samples=n,
                                  failure=row.get('failure'), contact_review=metrics['contact']['review'], **b)
                print(variant, name, n, rows[name]['success'], b['vs_quiet'], flush=True)
        result[variant] = rows
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = check(args.folder)
    if args.output:
        with args.output.open('x') as out:
            json.dump(result, out, indent=2, allow_nan=False)
