"""Diagnostic: replay Warp *conditions* in live MuJoCo, not saved actions.

Use the exact 9741 primary reset/force, 50 Hz command bridge, 20 ms linear
interpolation and 1 mm thumb controller. Keep the original MuJoCo referee,
including its strict instantaneous load, contact and final stillness checks.
20 ms net vectors are an additional diagnostic only. This is not a new seed.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from coforobo.night.night_shift import ROOT, NIGHT, atomic, stamp
from coforobo.night.warp_series import name

PRIMARY = NIGHT / 'warp_9741'
DIRECTORY = NIGHT / 'transfer_9741'
LEAD = NIGHT / 'lead_9741'


def jobs():
    for path in sorted(PRIMARY.glob('*.json')):
        row = json.loads(path.read_text())
        if row.get('execution_error') or row.get('observer') or name(row) != path.stem:
            raise ValueError(f'Invalid primary record {path}')
        yield path.stem, row


def force_profile(push, n=28200):
    force = np.zeros((n, 2))
    if push is not None:
        start, fx, fy = push
        if (not 1200 < start < 3200 or start % 20 or not 0 < np.hypot(fx, fy) <= 15
                or start + 20 > n):
            raise ValueError('Expected a one-step WBC disturbance')
        force[int(start):int(start)+20] = np.asarray([fx, fy], dtype=np.float32)
    return force


def net_peak(vectors):
    """Norm AFTER averaging world-frame net force, only complete intervals."""
    if vectors.ndim != 2 or vectors.shape[1] != 3 or not np.isfinite(vectors).all():
        raise ValueError('Invalid net force trace')
    length = len(vectors)//20*20
    if length == 0:
        return None
    mean = vectors[:length].reshape(-1, 20, 3).mean(1)
    return float(np.linalg.norm(mean, axis=1).max())


def right_lead(previous, target):
    """Six ms of bounded first-order prediction from two 20 ms commands.

    Always on for the right shoulder/elbow/wrist. No future samples, force,
    button state, timestamps, or changes to the referee's evaluation windows.
    """
    if previous.shape != target.shape or target.shape[-1] != 45:
        raise ValueError('Expected paired H2 commands')
    adjusted = target.copy()
    arm = slice(31, 38)
    delta = target[..., arm]-previous[..., arm]
    adjusted[..., arm] += np.clip(delta*(6/20), -.001, .001)
    return adjusted


def trial(job, path, *, lead=False):
    import mujoco as mj
    import torch
    from coforobo.policies.chunk_bridge import ChunkBridge
    from coforobo.perception.dino_chunks import DinoChunks
    from coforobo.world.grind import CycleError
    from coforobo.world.h2_servo import Servo
    from coforobo.perception.head_camera import ROWS, COLS
    from coforobo.world.pickup import SCENE, PickupCycle
    from coforobo.world.pickup_bc import place
    from coforobo.policies.run_dino import stereo
    from coforobo.policies.run_policy import Referee
    from coforobo.policies.run_stream import create_actor

    torch.set_num_threads(1)
    scene = np.array(job['scene'])
    actor = DinoChunks() if job['method'] == 'dino' else create_actor(job['method'])
    model = mj.MjModel.from_xml_path(str(SCENE))
    place(model, scene[:3])
    model.body('grinder').pos[:2] += scene[3:]
    target = np.zeros(model.nq)
    joints = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    np.testing.assert_array_equal(joints, np.arange(7, 52))
    target[joints] = actor.start
    cycle = PickupCycle(model, {'init': lambda _: target}, initial_path='init')
    cycle.servo = Servo(model, relief_mm=1.)
    judge = Referee(cycle)
    data = cycle.data
    if cycle.dt != .001 or model.neq:
        raise ValueError('Expected the unconstrained 1 kHz pickup model')
    basket = model.body('basket').id
    fixture = model.geom('fork').id
    base = model.geom('basket_base').id
    force = force_profile(job['disturbance'])
    vectors = np.zeros((len(force), 3))
    wrench = np.empty(6)
    actions, poses = [], []
    previous = actor.start.astype(np.float32).astype(float)
    nominal = [previous.copy()]
    failure = ''
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        bridge = ChunkBridge(actor, lambda: (stereo(renderer, data), None), .02)
        try:
            for k in range(0, len(force), 20):
                mj.mj_forward(model, data)
                desired = bridge.step(data.qpos[joints].astype(np.float32)).astype(np.float32).astype(float)
                if lead:
                    nominal.append(desired)
                    desired = right_lead(nominal[-2], nominal[-1])
                poses.append(data.qpos.copy())
                actions.append(desired)
                for t, action in enumerate(np.linspace(previous, desired, 21)[1:], k):
                    data.xfrc_applied[basket, :2] = force[t]
                    target[joints] = action
                    judge.step(t, target)
                    # No sensor values go to the actor. Re-express all basket/fork
                    # contacts in a common world frame, including friction.
                    if cycle.trace['fork_n'][-1] > 0:
                        for i, contact in enumerate(data.contact):
                            a, b = contact.geom
                            if {a, b} == {fixture, base}:
                                mj.mj_contactForce(model, data, i, wrench)
                                sign = 1 if b == base else -1
                                vectors[t] += sign * (contact.frame.reshape(3, 3).T @ wrench[:3])
                previous = desired
            judge.check()
            if cycle.dose < 1 or max(cycle.trace['travel']) > .008:
                raise CycleError('Dose or button travel failed')
        except (CycleError, ValueError) as error:
            failure = str(error)
    n = len(cycle.trace['fork_n'])
    if n < 3700:
        raise RuntimeError(f'Incomplete transfer before post-push measurement: {failure}')
    # A rejected step is not appended to the native trace. Never interpret
    # the partial peak as the full peak for an interrupted simulation.
    extra = dict(nominal=nominal, right_lead_ms=6) if lead else {}
    with path.open('xb') as f:
        np.savez_compressed(f, scene=scene, method=job['method'], relief_mm=1., dt=cycle.dt, **extra,
                            force=force[:n], fork_vector=vectors[:n], actions=actions,
                            qpos_before=poses, failure=failure, **bridge.telemetry(),
                            **{k: cycle.trace[k] for k in ('basket_xyz', 'fork_n', 'dose', 'travel', 'pad_n', 'steady')})


def assess(job, path, *, lead=False):
    with np.load(path, allow_pickle=False) as data:
        failure = str(data['failure'])
        xyz, fork, vectors = data['basket_xyz'], data['fork_n'], data['fork_vector']
        n = len(fork)
        if not (3700 <= n <= 28200 and data['dt'] == .001 and data['relief_mm'] == 1.
                and str(data['method']) == job['method'] and ('stream_active' in data) == (job['method'] == 'stream_v1')
                and xyz.shape == vectors.shape == (n, 3) and np.isfinite(xyz).all() and np.isfinite(fork).all()):
            raise ValueError('Bad transfer trace')
        if lead != ('right_lead_ms' in data):
            raise ValueError('Wrong lead condition')
        if lead:
            if int(data['right_lead_ms']) != 6 or job['method'] != 'stream_v1':
                raise ValueError('Wrong right-arm lead setting')
            nominal = data['nominal']
            np.testing.assert_array_equal(data['actions'], right_lead(nominal[:-1], nominal[1:]))
        np.testing.assert_array_equal(data['scene'], job['scene'])
        np.testing.assert_array_equal(data['force'], force_profile(job['disturbance'], n))
        np.testing.assert_allclose(xyz[0, :2], job['scene'][:2], atol=1e-6)
        if not failure and not (n == 28200 and data['dose'][-1] == 1. and fork.max() <= 12.
                                and data['travel'].max() <= .008 and data['pad_n'].max() <= 6.
                                and data['steady'][-1500:].all() and xyz[-1, 2]-xyz[0, 2] > .11):
            raise ValueError('Invalid positive MuJoCo transfer record')
        return dict(trial=name(job), index=job['index'], method=job['method'], pushed=job['disturbance'] is not None,
                    warp_ok=job['success'], mujoco_ok=not failure, failure=failure or None, recorded_ms=n,
                    shift_mm=float(1000*np.linalg.norm(xyz[3699, :2]-xyz[0, :2])),
                    normal_peak_N=float(fork.max()) if not failure else None,
                    net_peak_N=net_peak(vectors) if not failure else None)


def results(directory=DIRECTORY, *, complete=False, lead=False):
    rows = []
    for stem, job in jobs():
        if lead and job['method'] != 'stream_v1':
            continue
        path = directory / (stem + '.json')
        if not path.exists():
            continue
        row = json.loads(path.read_text())
        if row != assess(job, path.with_suffix('.npz'), lead=lead):
            raise ValueError(f'Inconsistent transfer score: {stem}')
        rows.append(row)
    if complete and len(rows) != (9 if lead else 18):
        raise ValueError('Incomplete transfer retests')
    return rows


def diagnostic(directory=DIRECTORY, *, complete=False, lead=False):
    """Keep incomplete force traces and differing referee outcomes visible."""
    rows = results(directory, complete=complete, lead=lead)
    for r in rows:
        primary = PRIMARY / (r['trial'] + '.npz')
        if primary.exists():
            with np.load(primary, allow_pickle=False) as data:
                r['warp_peak_N'] = float(data['fork_n'].max())
                xy = data['qpos_before'][[0, 185], 53:55].astype(float)
                r['warp_shift_mm'] = float(1000*np.linalg.norm(xy[1]-xy[0]))
        with np.load(directory / (r['trial']+'.npz'), allow_pickle=False) as data:
            r['recorded_net_N'] = net_peak(data['fork_vector'])
            r['recorded_normal_N'] = float(data['fork_n'].max())
            # The referee requires 120 ms of consecutive latched readings
            # by the end of the push window. Dose begins on the latch step.
            if r['recorded_ms'] >= 15460:
                r['latched_ms'] = int((data['dose'][:15460] > 0).sum())
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--report', action='store_true')
    parser.add_argument('--trial')
    parser.add_argument('--directory', type=Path)
    parser.add_argument('--lead', action='store_true', help='Separate right-arm lead study, stream only')
    parser.add_argument('--until', type=int)
    args = parser.parse_args()
    directory = (args.directory or (LEAD if args.lead else DIRECTORY)).resolve()
    if args.trial:
        job = dict(jobs())[args.trial]
        if args.lead and job['method'] != 'stream_v1':
            parser.error('Lead comparison is stream_v1 only')
        dest = directory / (args.trial+'.npz')
        trial(job, dest, lead=args.lead)
        print(json.dumps(assess(job, dest, lead=args.lead), allow_nan=False))
        return
    if not (args.verify or args.report):
        directory.mkdir(parents=True, exist_ok=True)
        for stem, job in jobs():
            if args.lead and job['method'] != 'stream_v1':
                continue
            if ((args.until and time.time() >= args.until-300) or (NIGHT / 'STOP').exists()
                    or (directory / 'STOP').exists()):
                break
            path = directory / (stem+'.json')
            if path.exists():
                continue
            print(stamp(time.time()), 'start', stem, flush=True)
            cmd = [sys.executable, '-u', '-m', 'coforobo.policies.solver_transfer', '--trial', stem, '--directory', str(directory)]
            if args.lead:
                cmd.append('--lead')
            result = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, text=True, timeout=300, cwd=ROOT)
            row = json.loads(result.stdout.strip().splitlines()[-1])
            atomic(path, json.dumps(row, indent=2, allow_nan=False))
            print(stamp(time.time()), row['failure'] or 'pass', flush=True)
    rows = results(directory, complete=args.verify, lead=args.lead)
    print(len(rows), 'verified matched-condition retests')
    for method in (('stream_v1',) if args.lead else ('dino', 'stream_v1')):
        for pushed in (True, False):
            group = [r for r in rows if r['method'] == method and r['pushed'] == pushed]
            print(method, 'push' if pushed else 'static', 'MuJoCo', sum(r['mujoco_ok'] for r in group),
                  'Warp', sum(r['warp_ok'] for r in group), 'out of', len(group))


if __name__ == '__main__':
    main()
