"""Independent checks of the instrumented controller and native paired physical trials."""
import argparse
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np

from coforobo.night.audit_stream import events, read_log, require, setup
from coforobo.night.audit_warp import check as warp_check
from coforobo.night.force_audit import describe
from experiments.common.barista import VERSION, assess as physical_assess
from experiments.common.controller import Controller
from experiments.common.dex3 import Dex3Skin
from experiments.common.feedback_trial import SEED, cases
from experiments.common.fusion import FOLDER, WEIGHTS
from experiments.common.policy import ROOT
from experiments.common.proprio import Packet, SensorBus, actuator_map
from experiments.common.replay_sensors import scene


def assess(folder, *, warp=False):
    with np.load(folder/'world.npz', allow_pickle=False) as w, np.load(folder/'telemetry.npz', allow_pickle=False) as t:
        require(float(t['dt']) == .001, 'Unexpected telemetry rate')
        n = len(t['q'])
        with np.load(WEIGHTS, allow_pickle=False) as checkpoint:
            np.testing.assert_array_equal(t['weights'], checkpoint['weights'])
        for key, shape in [('q', (45,)), ('dq', (45,)), ('tau', (45,)), ('imu', (2, 10)),
                           ('touch', (2, 33)), ('command', (45,)), ('wrench', (2, 6))]:
            value = t[key]
            require(value.shape == (n, *shape) and np.isfinite(value).all(), f'Bad {key} trace')
        result = dict(steps=n, enabled=bool(t['enabled']), extra_mm=float(t['extra_mm'].max()),
                      updates=int(np.count_nonzero(t['extra_mm'] > 1e-8)))
        require(0 <= result['extra_mm'] <= .28 and (result['enabled'] or not result['updates']), 'Bad addition')
        result_path = folder/'result.json'
        row = json.loads(result_path.read_text()) if result_path.exists() else {}
        if row.get('criterion') == VERSION:
            log = dict(w)
            metrics = physical_assess(log, log['scene' if warp else 'truth'], log.get('disturbance'),
                                      vectors=log.get('force_vectors'))
            # The contact whitelist can abort AFTER the final command but
            # before a valid force sample exists. Never count that as a step.
            partial_command = (not warp and bool(log['interrupted']) and not row['task_success']
                               and row.get('failure', '').startswith('Unexpected contact'))
            completed = len(log['dose'])*(20 if warp else 1)
            require(n == completed + int(partial_command), 'Unsynchronized telemetry')
            result['unscored_terminal_commands'] = int(partial_command)
            for key, value in metrics.items():
                if key != 'failure':
                    require(row[key] == value, 'Invalid physical metric: '+key)
            return dict(**result, **metrics)
        if warp:
            require(n == 28000, 'Not a full WBC rollout')
            result['warp'] = warp_check(dict(w))
            np.testing.assert_allclose(t['relief_mm'][19::20], w['relief_mm'], atol=1e-8)
            truth = w['qpos_before']
            base = t['base'][::20]
            force = w['fork_n']
        else:
            if 'failure' in row:
                require(bool(w['interrupted']) and not row['dual'], 'Interrupted cycle passed')
                return dict(**result, failure=row['failure'], dual=False)
            require(n == 28200 and not w['interrupted'] and w['dose'][-1] == 1 and w['steady'][-1500:].all(),
                    'Incomplete cycle')
            require(w['travel'].max() <= .008 and (w['travel'] >= .004).sum() >= 80, 'Switch travel')
            require(w['grip_n'][-1500:].min() > .5 and w['basket_xyz'][-1, 2]-w['basket_xyz'][0, 2] > .11,
                    'Invalid final grasp')
            vectors = w['force_vectors']
            for i, (name, limit) in enumerate((('fork', 12.), ('pad', 6.))):
                metrics = describe(w[name+'_n'], vectors[:, i], limit)
                require(metrics == row[name] and metrics['normal_peak_N'] <= limit, 'Bad native force score')
            dual = not (row['fork']['over_limit_ms'] or row['pad']['over_limit_ms'])
            require(dual == row['dual'], 'Wrong 20 ms score')
            truth, base = w['qpos'], t['base']
            force = np.linalg.norm(vectors[:, 0].reshape(-1, 20, 3).mean(axis=1), axis=1)
            result.update(dual=dual, vector_1ms_peak_N=row['fork']['vector_1ms_peak_N'])
        error = 1000*np.linalg.norm(truth[:, :3]-base[:, :3], axis=1)
        estimates = t['estimate_N'][::20]
        contact = force > .25
        require(contact.any(), 'No measured fork load')
        result.update(peak_N=float(force.max()), contact_mae_N=float(abs(force[contact]-estimates[contact]).mean()),
                      base_max_mm=float(error.max()), base_p95_mm=float(np.percentile(error, 95)),
                      final_mass_proxy_g=float(-1000*np.mean(t['wrench'][-1000:, 0, 2])/9.81))
    return result


def replay(folder, *, residual=None, student_root=None, joint_checkpoint=None):
    """Replay controller from cameras and packets; recompute sensor readings in a separate world."""
    import torch
    from coforobo.policies.run_stream import create_actor
    torch.set_num_threads(1)
    t, w = [read_log(folder/(name+'.npz')) for name in ('telemetry', 'world')]
    from experiments.common.appearance import check_exposures
    check_exposures(w)
    name = str(w.get('policy', ''))
    transformer = name in ('transformer', 'joint_ppo')
    student = transformer or name == 'student'
    if student:
        row = json.loads((folder/'result.json').read_text())
        require(student_root is not None and residual is None and 'station_vision' not in w,
                'Student replay needs its own weights, no overrides')
        if name == 'joint_ppo':
            from experiments.ppo.joint_policy import load_actor
            require(joint_checkpoint is not None, 'Joint PPO checkpoint required')
            actor = load_actor(student_root, joint_checkpoint)
        elif transformer:
            from experiments.transformer.attn_actor import TransformerActor
            actor = TransformerActor(student_root, motor_gain=row.get('motor_gain', 1.))
        else:
            from experiments.transformer.student import Student
            actor = Student(student_root, ablation=row['ablation'])
        require(row['models'] == actor.models, 'Student checkpoint mismatch')
        np.testing.assert_array_equal(w['image_ms'], np.arange(0, 28200, 100))
        require(w['rgb'].shape == (282, 2, 448, 544, 3) and len(w['ctrl']) == 28200
                and w['rgb'].dtype == np.uint8 and not w['interrupted'], 'Incomplete sensor history')
        result = dict(samples=len(w['image_ms']), policy=name)
    else:
        result = events(w)
        actor = create_actor('stream_v1')
    hand = None
    if 'grip_actions' in w:
        from experiments.grip.grip_live import GripResidual
        require(transformer and 'grip_policy' in row, 'Missing residual identity')
        hand = GripResidual(row['grip_policy']['checkpoint'], row['grip_policy'].get('gain', 1.))
        require(hand.info == row['grip_policy'], 'Wrong grip PPO weights')
    m = setup(w, scene(moving='station_xy' in w))
    d = mj.MjData(m)
    from experiments.feedback.grasp import ConfirmGrip, HandFault
    gate = ConfirmGrip() if not student and 'waiting' in w else None
    fault = HandFault(*w['hand_fault_ms']) if 'hand_fault_ms' in w else None
    refresh = None
    if 'station_vision' in w:
        from experiments.feedback.refresh import StationVision
        refresh = StationVision()
    if 'station_xy' in w:
        origin = d.mocap_pos[0, :2].copy()-w['grinder_xy']
    bus, skin = SensorBus(m), Dex3Skin(m)
    controller = Controller(enabled=bool(t['enabled']))
    order = actuator_map(m)
    d.qpos[7:52] = previous = actor.start.copy()
    start, fx, fy = w.get('disturbance', [-100, 0., 0.])
    duration = 25
    if 'air_impulse' in w:
        require('disturbance' not in w, 'Unexpected overlapping impulses')
        start, duration, fx, fy = w['air_impulse']
    push = d.xfrc_applied[m.body('basket').id, :2]
    from experiments.common.disturb import recorded_push
    reflex = None
    body_push, recorded_force = recorded_push(w)
    if body_push is not None:
        body_force = d.xfrc_applied[m.body(body_push.link).id]
    if 'reflex_weights' in w:
        from experiments.feedback.reflex import Reflex
        reflex = Reflex(w['reflex_weights'])
        require(reflex.digest == row['reflex_sha256'], 'Different fast policy')
    image = 0
    errors = dict(physics=0., packet=0., command=0., target=0., forces=0.)
    streams = {key: t[key] for key in Packet.__annotations__}
    for i, recorded in enumerate(w['ctrl']):
        packet = Packet(**{k: values[i] for k, values in streams.items()})
        if i % actor.decision_ms == 0:
            if gate is not None and gate.wait(previous):
                chunk = np.repeat(previous[None], actor.decision_ms, axis=0)
                if refresh is not None:
                    refresh.held()
            else:
                rgb = None
                if actor.needs_image:
                    require(w['image_ms'][image] == i, 'Different image request')
                    rgb = w['rgb'][image]
                    image += 1
                if transformer:
                    chunk, _, _ = actor.act_packet(rgb, packet, order)
                else:
                    chunk, _, _ = actor.act(rgb, packet.q[order])
                if refresh is not None:
                    chunk = refresh.adjust(actor, rgb, packet.q[order], chunk)
                if residual is not None:
                    chunk = residual.adjust(packet, chunk, actor.log[-1][3])
        if transformer:
            actor.observe_packet(packet)
        else:
            actor.remember(packet.q[order])
            if student:
                actor.observe_touch(packet.touch[0])
        if gate is not None:
            gate.observe(packet.touch[0])
        desired = chunk[i % actor.decision_ms]
        command = controller.command(packet, desired, (desired-previous)*1000.)
        if hand is not None:
            command = hand.apply(packet, command, order, m.actuator_ctrlrange)
        if reflex is not None:
            command = reflex.apply(packet, command)
        if fault is not None:
            command = fault.apply(i, command)
        previous = desired
        errors['target'] = max(errors['target'], float(abs(desired-t['desired'][i]).max()))
        errors['command'] = max(errors['command'], float(abs(np.clip(command, *m.actuator_ctrlrange.T)-recorded).max()))
        if i == start:
            push[:] = fx, fy
        elif i == start+duration:
            push[:] = 0.
        if body_push is not None:
            body_push.apply(body_force, i)
            require(np.array_equal(recorded_force[i], body_force), 'Wrong robot force')
        errors['physics'] = max(errors['physics'], float(abs(d.qpos-w['qpos'][i]).max()))
        if 'station_xy' in w:
            d.mocap_pos[0, :2] = origin+w['station_xy'][i]
        mj.mj_step1(m, d)
        sensed = bus.read(d.sensordata)
        for k in streams:
            errors['packet'] = max(errors['packet'], float(abs(getattr(sensed, k)-getattr(packet, k)).max()))
        d.ctrl[:] = recorded
        mj.mj_step2(m, d)
        bus.latch(d.sensordata, skin.sample(d))
        actual = np.stack([d.sensor('judge_'+s).data for s in ('fork', 'pad')])
        errors['forces'] = max(errors['forces'], float(abs(actual-w['force_vectors'][i]).max()))
    require(not d.warning.number.any() and image == len(w['image_ms']) and max(errors.values()) < 1e-6,
            f'Independent replay failed: {errors}')
    if reflex is not None:
        np.testing.assert_allclose(reflex.trace, w['reflex_actions'], atol=1e-8, rtol=0.)
        result['reflex_actions'] = len(reflex.trace)
    if hand is not None:
        for key, actual in hand.diagnostics().items():
            np.testing.assert_allclose(actual, w[key], atol=1e-6, rtol=0.)
        result['grip_update'] = hand.info['update']
    if student:
        for key, actual in actor.diagnostics().items():
            if key != 'policy':
                np.testing.assert_allclose(actual, w[key], atol=1e-6, rtol=0.)
        result['wait_ms'] = int(w['waiting'].sum()*100)
    if gate is not None:
        np.testing.assert_array_equal(gate.trace, w['waiting'])
        result['wait_ms'] = int(sum(gate.trace)*actor.decision_ms)
    if refresh is not None:
        for key, actual in refresh.diagnostics().items():
            np.testing.assert_allclose(actual, w[key], atol=1e-6, rtol=0.)
        indices = np.flatnonzero(w['station_vision'][:, 3])
        result['station_update_ms'] = int(indices[0])*100 if indices.size else None
    return dict(**result, errors=errors)


def main():
    from coforobo.night.night_trial import condition
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, default=FOLDER/f'study_{SEED}')
    p.add_argument('--warp', type=Path)
    p.add_argument('--replay', action='store_true')
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    results = {}
    for index, suite, enabled, stem in cases():
        folder = args.study/stem
        row = json.loads((folder/'result.json').read_text())
        if row.get('criterion') == VERSION:
            from experiments.common.barista import condition as paired_condition
            pose, push = paired_condition(SEED, index, suite)
        else:
            pose, push = condition(SEED, index, suite)
        np.testing.assert_array_equal(row['scene'], pose)
        require(row['push'] == push and row['fusion'] == enabled, 'Wrong paired conditions')
        results[stem] = assess(folder)
        require(results[stem]['enabled'] == enabled, 'Wrong feedback mode')
    if args.warp:
        results['warp'] = assess(args.warp, warp=True)
    if args.replay:
        results['replay'] = replay(args.study/'01_push_fusion')
        if args.warp:
            # The same dampratio XML compiles to different actuator kd in 3.11 and 4.1.
            cmd = [str(ROOT/'wbc/.venv/bin/python'), '-m', 'experiments.common.replay_servo', str(args.warp.resolve())]
            results['warp_servo_replay'] = json.loads(subprocess.check_output(cmd, cwd=ROOT, text=True))
    text = json.dumps(results, indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as out:
            out.write(text)
    print(text)


if __name__ == '__main__':
    main()
