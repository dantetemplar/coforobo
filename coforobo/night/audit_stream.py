"""Independent checks of a sparse stereo log and open-loop motor/impulse replay."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from coforobo.world.pickup import SCENE
from coforobo.world.pickup_bc import place
from coforobo.world.robot import OUT


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def read_log(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def events(log):
    period = int(log['chunk_ms'])
    length = len(log['ctrl'])
    times = log['image_ms']
    require(float(log['dt']) == .001 and period == 100 and length == 28200,
            'Expected the complete streaming trial at 1 kHz')
    require(times.ndim == 1 and len(times) and times[0] == 0 and np.all(np.diff(times) > 0)
            and np.all(times % period == 0) and times[-1] < length, 'Invalid sparse capture times')
    require(log['rgb'].shape == (len(times), 2, 448, 544, 3) and log['rgb'].dtype == np.uint8,
            'Expected two RGB images per captured instant')
    for key in ('stream_active', 'stream_locked', 'stream_confidence', 'stream_code'):
        require(len(log[key]) == length // period, f'Invalid number of {key} samples')
    confidence = log['stream_confidence']
    require(np.all((confidence >= 0) & (confidence <= 1)), 'Invalid confidence')
    first = {}
    for key in ('stream_active', 'stream_locked'):
        signal = log[key]
        require(not np.any(signal[:-1] & ~signal[1:]), f'Non-monotone {key}')
        indices = np.flatnonzero(signal)
        first[key] = int(indices[0] * period) if len(indices) else None
    if first['stream_active'] is not None:
        k = first['stream_active']//period
        require(k > 0 and confidence[k-1:k+1].min() > .8, 'Missing two-frame confirmation')
    result = dict(samples=len(times), activated_ms=first['stream_active'], locked_ms=first['stream_locked'])
    if 'disturbance' in log:
        start, fx, fy = log['disturbance']
        require(1200 < start < 3200 and float(start).is_integer() and np.isfinite([fx, fy]).all(),
                'Invalid push')
        result.update(push_ms=int(start), impulse_Ns=float(np.hypot(fx, fy)*.025))
        if result['activated_ms'] is not None:
            result['delay_ms'] = result['activated_ms'] - int(start)
    return result


def setup(log, model=None):
    if model is None:
        model = mj.MjModel.from_xml_path(str(SCENE))
    place(model, log['truth'][:3])
    np.testing.assert_array_equal(log['grinder_xy'], log['truth'][3:])
    model.body('grinder').pos[:2] += log['grinder_xy']
    return model


def sensor_audit(log, method):
    """Feed only sparse recorded pixels and joint angles back to the actor."""
    from coforobo.policies.run_stream import create_actor
    actor = create_actor(method)
    if log.get('cuda_graph', False):
        actor.encoder.accelerate()
    joint_pos = log['qpos'][:, 7:52]
    decisions, targets = [], []
    k = 0
    for i in range(0, len(joint_pos), actor.decision_ms):
        image = None
        if actor.needs_image:
            require(k < len(log['image_ms']) and log['image_ms'][k] == i, 'Unexpected sensor request')
            image = log['rgb'][k]
            k += 1
        chunk, weights, _ = actor.act(image, joint_pos[i])
        decisions.append(weights)
        targets.append(chunk)
        for q in joint_pos[i:i+len(chunk)]:
            actor.remember(q)
    require(k == len(log['rgb']), 'Unused stereo observations')
    np.testing.assert_allclose(decisions, log['attention'], atol=1e-5)
    for key, value in actor.diagnostics().items():
        np.testing.assert_allclose(value, log[key], atol=1e-5, err_msg=key)
    return np.vstack(targets), actor.start


def drive_audit(targets, initial, qpos, qvel, controls, *, servo_factory=None):
    """Bridge the actor and motor replays without access to the passive scene.

    Rebuild the bias terms and stabilized motor commands using the standalone
    floating H2 model. Recorded velocities/base odometry are only used by the
    low-level servo, never as additional input to the action networks.
    """
    from coforobo.world.h2_servo import Servo
    robot = mj.MjModel.from_xml_path(str(OUT / 'wbc_pickup_h2.xml'))
    require(robot.nq == 52 and robot.nv == 51 and robot.nu == 45, 'Unexpected robot layout')
    require(qpos.shape == (len(targets), robot.nq) and qvel.shape == (len(targets), robot.nv),
            'Expected robot-only proprioception')
    require(controls.shape == targets.shape == (len(qpos), robot.nu), 'Wrong action shape')
    data = mj.MjData(robot)
    servo = Servo(robot) if servo_factory is None else servo_factory(robot)
    previous = initial
    worst = 0.
    for desired, q, v, actual in zip(targets, qpos, qvel, controls, strict=True):
        data.qpos[:] = q
        data.qvel[:] = v
        mj.mj_fwdPosition(robot, data)
        mj.mj_fwdVelocity(robot, data)
        command = servo.command(desired, (desired-previous) / .001, q, v, data.qfrc_bias)
        delta = np.abs(np.clip(command, *robot.actuator_ctrlrange.T)-actual).max()
        require(np.isfinite(delta) and delta < 1e-5, 'Policy does not explain recorded motor controls')
        worst = max(worst, float(delta))
        previous = desired
    return worst


def physics(log, *, forces=None):
    """The only writes to the moving world after reset are ctrl and an external wrench."""
    model = setup(log, forces.model if forces is not None else None)
    data = mj.MjData(model)
    joints = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    require(model.neq == 0 and model.body('basket').parentid.item() == 0
            and model.joint('portafilter').type.item() == mj.mjtJoint.mjJNT_FREE,
            'The tool must be physically free')
    data.qpos[joints] = log['qpos'][0, joints]
    start, fx, fy = log.get('disturbance', [-100, 0., 0.])
    wrench = data.xfrc_applied[model.body('basket').id, :2]
    worst = 0.
    for i, (ctrl, expected) in enumerate(zip(log['ctrl'], log['qpos'], strict=True)):
        data.ctrl[:] = ctrl
        if i == start:
            wrench[:] = fx, fy
        elif i == start+25:
            wrench[:] = 0.
        worst = max(worst, float(np.max(np.abs(data.qpos-expected))))
        mj.mj_step(model, data)
        if forces is not None:
            forces.sample(data, log['fork_n'][i], log['pad_n'][i])
    require(worst < 1e-6 and not data.warning.number.any(), 'Motor-only simulation disagrees with log')
    return worst


def audit(path, method=None, *, forces=None, servo_factory=None):
    log = read_log(path)
    result = events(log)
    for key in ('ctrl', 'qpos', 'qvel', 'basket_xyz', 'stream_code', 'grip_n', 'mat_n',
                'dose', 'pad_n', 'fork_n', 'travel'):
        require(np.isfinite(log[key]).all(), f'Nonfinite {key}')
    np.testing.assert_allclose(log['basket_xyz'], log['qpos'][:, 53:56], atol=1e-7)
    np.testing.assert_allclose(log['travel'], log['qpos'][:, 52], atol=1e-7)
    xy = log['basket_xyz'][:, :2]
    dz = (log['basket_xyz'][:, 2]-log['basket_xyz'][0, 2])*1000
    require(log['mat_n'][100:1000].mean() > 1 and log['grip_n'][:1000].max() < .05,
            'Not supported on mat at start')
    require(dz[6600] > 110 and log['mat_n'][6600:].max() < .1, 'No unassisted lift')
    require(log['grip_n'][-1500:].min() > .5 and log['steady'][-1500:].all(), 'Not steady in hand')
    require(log['fork_n'].max() <= 12 and log['pad_n'].max() <= 6 and log['travel'].max() <= .008,
            'Overload')
    press = (log['pad_n'] > .2) & (log['travel'] >= .004) & (log['fork_n'] > .25)
    runs = np.flatnonzero(np.diff(np.r_[False, press, False])).reshape(-1, 2)
    require(len(runs) and (runs[:, 1]-runs[:, 0]).max() >= 80, 'No continuous 80 ms press')
    dose = log['dose']
    filling = (dose > 0) & (dose < 1)
    require(dose[0] == 0 and dose[-1] == 1 and np.all(np.diff(dose) >= 0)
            and np.diff(dose).max() <= 1/3500+1e-10 and (log['fork_n'][filling] > .25).all(),
            'Invalid conditional dose')
    result.update(trial=Path(path).name, replay_max_error=physics(log, forces=forces),
                  shift_mm=float(1000*np.linalg.norm(xy[3700]-xy[1200])), final_lift_mm=float(dz[-1]),
                  final_spread_mm=float(1000*np.ptp(log['basket_xyz'][-1500:], axis=0).max()),
                  fork_N=float(log['fork_n'].max()), pad_N=float(log['pad_n'].max()),
                  travel_mm=float(log['travel'].max()*1000), dose=float(dose[-1]))
    if method:
        targets, initial = sensor_audit(log, method)
        result['motor_command_max_error'] = drive_audit(targets, initial, log['qpos'][:, :52],
                                                        log['qvel'][:, :51], log['ctrl'], servo_factory=servo_factory)
        result['actor_replay'] = method
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path', type=Path, nargs='?', default=OUT / 'night/demo_v1.npz')
    parser.add_argument('--actor', help='Also verify that pixels and robot joints reproduce the action codes')
    args = parser.parse_args()
    print(json.dumps(audit(args.path, args.actor), indent=2, allow_nan=False))
