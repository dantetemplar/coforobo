"""Diagnose stationary contact failures without changing controller or success criteria.

The recorder is in the referee, never the actor. Command errors relative to
the privileged offline benchmark are calculated *after* simulation is over.
These are problem-selected debugging cases, not a held-out score.
"""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.interpolate import BSpline

from coforobo.world.grind import CycleError
from coforobo.perception.head_camera import ROWS, COLS
from coforobo.policies.motor_policy import basis
from coforobo.night.night_shift import NIGHT, atomic
from coforobo.night.night_trial import condition
from coforobo.world.pickup_bc import worker_model
from coforobo.world.robot import OUT
from coforobo.policies.run_dino import episode
from coforobo.policies.run_policy import Referee
from coforobo.policies.run_stream import create_actor
from coforobo.perception.stereo_model import CENTER, SCALE

CASES = [(7910, 4), (6317, 0), (7910, 0)]


def fork_force(model, data):
    wrench = np.empty(6)
    force = 0.
    pair = {model.geom('basket_base').id, model.geom('fork').id}
    for i, contact in enumerate(data.contact):
        if set(contact.geom) == pair:
            mj.mj_contactForce(model, data, i, wrench)
            force += wrench[0]
    return force


class SeatRecorder(Referee):
    def __init__(self, cycle):
        super().__init__(cycle)
        self.trace = []
        self.targets = {}
        self.arm_profile = []

    def step(self, t, target):
        if t in (2800, 4700, 5200, 6600, 11000, 11800, 12000, 12150):
            self.targets[t] = target[7:52].copy()
        d = self.cycle.data
        if t % 10 == 0:
            self.arm_profile.append((t, target[7:52].copy(), d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()))
        before = d.time
        try:
            super().step(t, target)
        finally:
            # Include the force spike that aborts Cycle.step *before* normal
            # telemetry append. A boundary refusal is not a physics sample.
            if 11400 <= t < 12300 and d.time > before:
                basket = d.body('basket')
                delta = (basket.xpos-d.site('dose_target').xpos)*1000
                tilt = np.degrees(np.arccos(np.clip(basket.xmat[8], -1, 1)))
                self.trace.append([t, *delta, tilt, fork_force(self.cycle.model, d), self.stable*1000])


def compare_commands(targets, scene):
    # Use a robot-only FK readout; it does not contain a grinder or a holder.
    model = mj.MjModel.from_xml_path(str(OUT / 'wbc_pickup_h2.xml'))
    data = mj.MjData(model)
    wrist = data.body('left_hand_mount')
    with np.load(OUT / 'policy/motor_bc.npz') as archive:
        weights = np.tensordot(basis((scene-CENTER)/SCALE), archive['weights'], axes=1)
        offline = BSpline(archive['knots'], weights, 3)

    def pose(command):
        data.qpos[7:] = command
        mj.mj_kinematics(model, data)
        return wrist.xpos.copy(), wrist.xmat.reshape(3, 3).copy()

    rows = {}
    for t, command in targets.items():
        a, ra = pose(command)
        b, rb = pose(offline(t))
        angle = np.degrees(np.arccos(np.clip((np.trace(ra.T@rb)-1)/2, -1, 1)))
        rows[t] = dict(wrist_delta_mm=((a-b)*1000).tolist(), angle_deg=float(angle))
    return rows


def summarize(values):
    if not values:
        return {}
    rows = np.array(values)
    # The next phase has a separate stability counter. Never include it in
    # the last 150 ms of the seat test on a successful case.
    rows = rows[rows[:, 0] < 12158]
    if not len(rows):
        return {}
    radial = np.linalg.norm(rows[:, 1:4], axis=1)
    contact = rows[:, 5] > .25
    aligned = radial < 6
    level = rows[:, 4] < 3
    good = contact & aligned & level
    final = rows[:, 0] >= 12008  # final 150 ms of the original seat check
    return dict(first_contact_ms=int(rows[contact, 0][0]) if contact.any() else None,
                last_ms=int(rows[-1, 0]), peak_N=float(rows[:, 5].max()),
                last_xyz_error_mm=rows[-1, 1:4].tolist(), last_distance_mm=float(radial[-1]),
                stable_ms=float(rows[-1, 6]), observed_final_ms=int(final.sum()),
                no_support_ms=int((~contact & final).sum()), misaligned_ms=int((~aligned & final).sum()),
                tilted_ms=int((~level & final).sum()), eligible_ms=int((good & final).sum()))


def diagnose(method, seed, index, directory, damping=0., lead=0., relief=0.):
    model = worker_model()
    scene, push = condition(seed, index, 'stationary')
    original = model.body('grinder').pos[:2].copy()
    model.body('grinder').pos[:2] += scene[3:]
    actor = create_actor(method)
    record = dict(scene=scene.tolist(), seed=seed, index=index, method=method,
                  yaw_damping=damping, descent_lead_ms=lead, relief_mm=relief)
    judges = []

    def servo(model):
        from coforobo.world.h2_servo import Servo
        from coforobo.world.wrist_observer import CHECKPOINT, WristObserver
        observer = WristObserver(CHECKPOINT) if relief else None
        return Servo(model, relief, observer=observer, yaw_damping=damping, descent_lead_ms=lead)

    def recorder(cycle):
        judges.append(SeatRecorder(cycle))
        return judges[-1]

    try:
        with mj.Renderer(model, height=ROWS, width=COLS) as renderer:
            try:
                record.update(episode(model, renderer, scene, actor=actor, push=push,
                                      telemetry=record, referee_type=recorder, servo_factory=servo))
            except (CycleError, ValueError) as exc:
                record['failure'] = str(exc)
    finally:
        model.body('grinder').pos[:2] = original
    judge, = judges
    record['seat'] = summarize(judge.trace)
    record['command_error'] = compare_commands(judge.targets, scene)
    record['correction'] = actor.committed
    prefix = directory / f'{method}_{seed}_{index:02d}'
    t, desired, qpos, qvel, ctrl = map(np.array, zip(*judge.arm_profile))
    np.savez_compressed(prefix.with_suffix('.npz'), samples=judge.trace, ms=t, target=desired,
                        qpos=qpos, qvel=qvel, ctrl_prev=ctrl,
                        names=['ms', 'dx_mm', 'dy_mm', 'dz_mm', 'tilt_deg', 'fork_N', 'stable_ms'])
    atomic(prefix.with_suffix('.json'), json.dumps(record, indent=2, allow_nan=False))
    print(seed, index, record.get('failure', 'pass'), record['seat'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', default='stream_v1')
    parser.add_argument('--case', type=int, nargs=2, metavar=('SEED', 'INDEX'))
    parser.add_argument('--yaw-damping', type=float, default=0.)
    parser.add_argument('--lead-ms', type=float, default=0.)
    parser.add_argument('--relief-mm', type=float, default=0.)
    parser.add_argument('--directory', type=Path, default=NIGHT / 'debug_seat')
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.directory.mkdir(exist_ok=True, parents=True)
    for seed, index in ([args.case] if args.case is not None else CASES):
        diagnose(args.method, seed, index, args.directory, args.yaw_damping, args.lead_ms, args.relief_mm)
