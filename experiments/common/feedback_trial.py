"""Physical H2 trials using only a hardware-shaped sensor interface to drive the robot."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.controller import Controller
from experiments.common.dex3 import Dex3Skin
from experiments.common.fusion import FOLDER
from experiments.common.proprio import SensorBus

SEED = 34265


def cases():
    for i, suite in ((0, 'push'), (0, 'stationary'), (1, 'push'), (2, 'push')):
        for enabled in (False, True):
            yield i, suite, enabled, f"{i:02d}_{suite}_{'fusion' if enabled else 'control'}"


def trial(job, *, learner=None, seed=SEED, capture=True, legacy=False, gru_control=None,
          fixture=None, refresh=None, gate=None, fault=None, student=None, grip_policy=None, collect=False, air_impulse=None,
          torso_push=None, reflex=None, robot_push=None):
    import torch
    from coforobo.night.force_audit import describe
    from coforobo.world.grind import CycleError
    from coforobo.perception.head_camera import ROWS, COLS
    from experiments.common.barista import assess, condition
    from experiments.common.station import StationCycle
    if legacy:
        if learner is not None:
            raise ValueError('Legacy referee is for historical feedback comparisons only')
        from coforobo.night.night_trial import condition
    from coforobo.world.pickup import PickupCycle
    from coforobo.world.pickup_bc import place
    from experiments.common.appearance import VERSION as camera_version, stereo
    from coforobo.policies.run_policy import Referee
    from coforobo.policies.run_stream import create_actor
    from experiments.common.replay_sensors import scene

    folder, index, suite, enabled, stem = job
    if collect and (student is None or legacy or learner is not None or grip_policy is not None):
        raise ValueError('Collect only from a single live packet policy')
    if student is not None and (legacy or not (capture or collect) or any(
            x is not None for x in (learner, gate, refresh, gru_control))):
        raise ValueError('Student cannot use teacher overrides')
    if refresh is not None and fixture is None:
        raise ValueError('Station adaptation needs a recorded fixture trajectory')
    if (gate is not None or fault is not None) and (legacy or learner is not None or not (capture or collect)):
        raise ValueError('Grip probe requires an isolated, recorded v2 evaluation')
    if capture:
        dest = folder/stem
        dest.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    pose, push = condition(seed, index, suite)
    if torso_push is not None or robot_push is not None:
        from experiments.common.disturb import RobotPush
        if torso_push is not None:
            if robot_push is not None or not isinstance(torso_push, RobotPush) or torso_push.target != 'torso':
                raise ValueError('Use robot_push alone to specify an H2 link')
            robot_push = torso_push
        prefix = 'torso' if torso_push is not None else 'robot'
        if not isinstance(robot_push, RobotPush) or legacy or not (capture or collect):
            raise ValueError('Body disturbances require an explicit v2 experiment')
    if air_impulse is not None:
        start, duration, fx, fy = air_impulse
        if (push is not None or not (capture or collect) or legacy or not isinstance(start, int) or not isinstance(duration, int)
                or not 0 <= start < start+duration <= 28200 or not 0 < np.hypot(fx, fy) <= 15.):
            raise ValueError('Invalid or overlapping test impulse')
    if fixture is not None:
        if legacy or learner is not None or not (capture or collect):
            raise ValueError('Station experiment requires a recorded v2 evaluation')
        path = fixture.path(pose)
        pose[3:] = path[0]
    row = dict(seed=seed, index=index, suite=suite, scene=pose.tolist(), push=push, fusion=enabled)
    model = scene(moving=fixture is not None)
    model.body('grinder').pos[:2] += pose[3:]
    if not np.isclose(model.body('basket').mass.item(), .380, rtol=0., atol=1e-10):
        raise ValueError('Expected the fixed 380 g portafilter')
    place(model, pose[:3])
    bus, skin = SensorBus(model), Dex3Skin(model)
    controller = Controller(enabled=enabled)
    actor = create_actor('stream_v1') if student is None else student
    packet_actor = hasattr(actor, 'act_packet')
    if student is not None:
        row.update(policy=getattr(actor, 'policy_name', 'student'), models=student.models, ablation=student.ablation)
    if getattr(actor, 'motor_gain', 1.) != 1.:
        row['motor_gain'] = actor.motor_gain
    if reflex is not None:
        if not packet_actor or grip_policy is not None or not (capture or collect):
            raise ValueError('Fast loop requires a packet policy with no additional grip residual')
        row['reflex_sha256'] = reflex.digest
    if grip_policy is not None:
        if not packet_actor or not capture:
            raise ValueError('Grip residual requires a recorded packet-actor rollout')
        row['grip_policy'] = grip_policy.info
    if gru_control is not None:
        if legacy or learner is not None or not capture or push is None:
            raise ValueError('Pixel substitution is only for isolated push diagnostics')
        gru_control.install(actor, pose, push)
        row['counterfactual'] = 'stationary_gru_only'
    order = controller.state.order

    class MeteredCycle(PickupCycle if legacy else StationCycle):
        def command(self, desired, speed):
            # Called between mj_step1 and mj_step2. No base pose, simulator
            # velocities, contact forces or qfrc_bias passed into control.
            packet = bus.read(self.data.sensordata)
            if packet_actor:
                actor.observe_packet(packet)
            else:
                actor.remember(packet.q[order])
                if student is not None:
                    student.observe_touch(packet.touch[0])
            if gate is not None:
                gate.observe(packet.touch[0])
            command = controller.command(packet, desired, speed)
            if grip_policy is not None:
                command = grip_policy.apply(packet, command, order, model.actuator_ctrlrange)
            if reflex is not None:
                command = reflex.apply(packet, command)
            if fault is not None:
                return fault.apply(len(controller.history)-1, command)
            return command

    target = np.zeros(model.nq)
    target[7:52] = actor.start
    cycle = MeteredCycle(model, {'init': lambda _: target}, initial_path='init')
    judge = Referee(cycle) if legacy else cycle
    data = cycle.data
    if fixture is not None:
        origin = data.mocap_pos[0, :2].copy()-path[0]
    wrench = data.xfrc_applied[model.body('basket').id, :2]
    if robot_push is not None:
        body_force = data.xfrc_applied[model.body(robot_push.link).id]
        body_forces = []
    vectors, images, image_ms, image_fill, attention = [], [], [], [], []
    if model.opt.timestep != .001 or model.neq or actor.decision_ms != 100:
        raise ValueError('Unexpected physical configuration')
    with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
        try:
            for k in range(0, 28200, actor.decision_ms):
                if fixture is not None:
                    data.mocap_pos[0, :2] = origin+path[k]
                mj.mj_forward(model, data)
                if gate is not None and gate.wait(cycle.prev):
                    # No advancement of the base action window. Physics, contact,
                    # tactile sampling and encoder history continue normally.
                    chunk = np.repeat(cycle.prev[None], actor.decision_ms, axis=0)
                    actor.log.append(actor.log[-1])
                    if refresh is not None:
                        refresh.held()
                    weights = attention[-1]
                else:
                    rgb = None
                    if actor.needs_image:
                        rgb = stereo(renderer, model, data, cycle.dose)
                        if capture:
                            images.append(rgb)
                            image_fill.append(cycle.dose)
                        image_ms.append(k)
                    packet = bus.read(data.sensordata)
                    try:
                        if packet_actor:
                            chunk, weights, _ = actor.act_packet(rgb, packet, order)
                        else:
                            chunk, weights, _ = actor.act(rgb, packet.q[order])
                    except ValueError as error:
                        if not str(error).startswith(('Unfamiliar joint history', 'Stereo scene inconsistent',
                                                      'Missing binocular')):
                            raise
                        raise CycleError(str(error)) from error
                    if refresh is not None:
                        chunk = refresh.adjust(actor, rgb, packet.q[order], chunk)
                    if learner is not None:
                        chunk = learner.adjust(packet, chunk, actor.log[-1][3])
                attention.append(weights)
                if chunk.shape != (100, 45) or not np.isfinite(chunk).all() or abs(chunk[0]-cycle.prev).max() > .025:
                    raise CycleError('Invalid or discontinuous command')
                for t, action in enumerate(chunk, k):
                    if push and t == push[0]:
                        wrench[:] = push[1:]
                    if push and t == push[0]+25:
                        wrench[:] = 0.
                    if air_impulse is not None:
                        if t == start:
                            wrench[:] = fx, fy
                        elif t == start+duration:
                            wrench[:] = 0.
                    if fixture is not None:
                        data.mocap_pos[0, :2] = origin+path[t]
                    if robot_push is not None:
                        robot_push.apply(body_force, t)
                        body_forces.append(body_force.copy())
                    target[cycle.pos] = action
                    problem = judge.step(t, target) if legacy else cycle.step(target)
                    bus.latch(data.sensordata, skin.sample(data))
                    vectors.append(np.stack([data.sensor('judge_'+s).data for s in ('fork', 'pad')]))
                    if problem:
                        raise CycleError(problem)
            judge.check()
            if cycle.dose < 1 or max(cycle.trace['travel']) > .008:
                raise CycleError('Dose or button travel failed')
        except CycleError as error:
            row['failure'] = str(error)
    log = {key: np.asarray(value) for key, value in cycle.trace.items()}
    if robot_push is not None:
        log[prefix+'_force'] = np.asarray(body_forces[:len(vectors)]).reshape(-1, 6)
        row[prefix+'_push'] = robot_push.array().tolist()
        if prefix == 'robot':
            row['robot_target'] = robot_push.target
    if grip_policy is not None:
        log.update(grip_policy.diagnostics())
    if student is not None:
        row['wait_ms'] = sum(int(r[1]) for r in student.records)*actor.decision_ms
    if gate is not None:
        log['waiting'] = np.asarray(gate.trace)
        row['wait_ms'] = int(log['waiting'].sum()*actor.decision_ms)
    if fault is not None:
        log['hand_fault_ms'] = np.array([fault.start, fault.end])
        row['hand_fault_ms'] = log['hand_fault_ms'].tolist()
    if fixture is not None:
        log['station_xy'] = path[:len(vectors)]
        if refresh is not None:
            log.update(refresh.diagnostics())
        ticks = np.flatnonzero(log['station_vision'][:, 3]) if refresh is not None else []
        row['station'] = dict(move_start_ms=fixture.start if fixture.moving else None,
                              duration_ms=fixture.duration, end_xy=path[-1].tolist())
        if student is None:
            row['station'].update(refresh=refresh is not None, update_ms=int(ticks[0])*100 if len(ticks) else None)
    if not legacy and vectors:
        n = len(vectors)
        log = {key: value[:n] for key, value in log.items()}
        evidence = dict(**log, **actor.diagnostics(), dt=cycle.dt, image_ms=image_ms,
                        interrupted='failure' in row)
        row.update(assess(evidence, pose, push, vectors=vectors, failure=row.get('failure')))
    if capture:
        controller.save(dest/'telemetry.npz')
        extra = {'disturbance': np.array(push)} if push else {}
        if reflex is not None:
            extra.update(reflex_weights=reflex.weights, reflex_actions=np.array(reflex.trace))
        if robot_push is not None:
            extra[prefix+'_push'] = robot_push.array()
            if prefix == 'robot':
                extra['robot_target'] = robot_push.target
        if air_impulse is not None:
            row['air_impulse'] = air_impulse
            extra['air_impulse'] = np.array(air_impulse)
        np.savez_compressed(dest/'world.npz', **log, **extra, **actor.diagnostics(), dt=cycle.dt,
                            rgb=images, image_ms=image_ms, image_fill=image_fill, appearance=camera_version,
                            attention=attention, truth=pose, grinder_xy=pose[3:],
                            chunk_ms=actor.decision_ms, force_vectors=vectors, interrupted='failure' in row)
    row.update(samples=len(vectors), dose=cycle.dose)
    if not legacy:
        row.setdefault('task_success', False)
    elif 'failure' not in row:
        for j, (name, limit) in enumerate((('fork', 12.), ('pad', 6.))):
            row[name] = describe(log[name+'_n'], np.asarray(vectors)[:, j], limit)
        row['lift_mm'] = 1000*(log['basket_xyz'][-1, 2]-cycle.floor_z)
        row['travel_mm'] = float(log['travel'].max()*1000)
        row['dual'] = not (row['fork']['over_limit_ms'] or row['pad']['over_limit_ms'])
    else:
        row['dual'] = False
    if capture:
        with (dest/'result.json').open('x') as out:
            json.dump(row, out, indent=2, allow_nan=False)
    if learner is not None or collect:
        return row, log, np.asarray(vectors)
    if legacy:
        return stem, row['dual'], row.get('failure'), row.get('fork', {}).get('vector_20ms_peak_N')
    return stem, row['task_success'], row.get('failure'), row.get('adaptation')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder', type=Path, default=FOLDER/f'barista_{SEED}')
    p.add_argument('--legacy', action='store_true', help='Reproduce the original tactile study only')
    p.add_argument('--workers', type=int, default=3)
    args = p.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, mp_context=get_context('spawn')) as pool:
        from functools import partial
        for result in pool.map(partial(trial, legacy=args.legacy), [(args.folder, *case) for case in cases()]):
            print(result, flush=True)
