"""Replay a landed source on official drives, then generate a privileged tamp/retract/park continuation."""
import argparse
import json
from pathlib import Path

import numpy as np
from coforobo_h2 import drives

from coforobo.audit.bare_score import evaluate
from coforobo.env.bare import BareCell, BareStation
from coforobo.policy.pickup_bc import park
from coforobo.teacher.bare_finish_teacher import Continuation
from coforobo.teacher.bare_turn import evaluate as evaluate_turn
from coforobo.util import digest, load, save


def replay_official(folder):
    info = load(folder/'initial.json')
    cfg = BareStation.from_record(info['domain'])
    m, bed = cfg.build()
    legacy_kp = m.actuator_gainprm[:, 0].copy()
    legacy_kd = -m.actuator_biasprm[:, 2].copy()
    drives.apply(m)
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = BareCell(cfg, m, bed, initial)
    drives.sync_servo(m, c.controller.servo)
    c.controller.servo.enable_teacher_feedforward(legacy_kp, legacy_kd)
    with np.load(folder/'world.npz') as data:
        nominal = data['nominal'].copy()
    goal = initial.copy()
    for i, cmd in enumerate(nominal):
        goal[c.pos] = cmd
        if error := c.step(goal):
            raise RuntimeError((i, error))
    return cfg, info, c, nominal


def snapshot(c, nominal, cfg, info):
    n = len(c.trace['ctrl'])
    trace = {k: np.asarray(v[:n]) for k, v in c.trace.items()}
    fields = np.asarray(c.fields)
    surface = c.powder.surface()
    result = evaluate_turn(dict(trace, fields=fields, spill=c.powder.lost, final_surface=surface),
                           cfg, None, c.return_tick)
    if not result['landed']:
        raise RuntimeError(('source not landed', result))
    q = trace['qpos']
    result.update(seed=cfg.seed, picked=bool(c.picked), dose=float(c.dose),
                  max_lift_mm=float((q[:, 55]-c.floor_z).max()*1000),
                  three_digit_ms=int((trace['grip_n'].min(1) > .5).sum()),
                  drives='unitree_rl_lab', teacher_ff=True)
    out_info = json.loads(json.dumps(info))
    out_info.update(drives='unitree_rl_lab', teacher_ff=True)
    world = dict(trace, fields=fields, spill=c.powder.lost, final_surface=surface,
                 nominal=nominal[:n], end_qpos=c.data.qpos, end_qvel=c.data.qvel)
    return out_info, result, world, n


def save_source(dest, info, result, world, c):
    dest.mkdir(exist_ok=False, parents=True)
    with (dest/'world.npz').open('xb') as f:
        np.savez_compressed(f, **world)
    c.controller.save(dest/'packets.npz')
    save(dest/'initial.json', info)
    save(dest/'result.json', result)


def finish(folder, dest, source_dest=None, yaw_end=65., press_limit=None, plateau=None):
    folder, dest = Path(folder), Path(dest)
    cfg, info, c, nominal = replay_official(folder)
    s_info, s_result, s_world, source_steps = snapshot(c, nominal, cfg, info)
    source_ref = folder
    if source_dest is not None:
        source_dest = Path(source_dest)
        if not source_dest.exists():
            save_source(source_dest, s_info, s_result, s_world, c)
        source_ref = source_dest
    dest.mkdir(exist_ok=False, parents=True)
    save(dest/'source.json', dict(scope='privileged continuation, training only', autonomous=False,
                                 source=str(source_ref), world=digest(source_ref/'world.npz'),
                                 seed=cfg.seed, yaw_end=yaw_end, drives='unitree_rl_lab', teacher_ff=True))
    teacher = Continuation(c)
    start = teacher.tick
    failure = None
    try:
        teacher.pickup(incline=teacher.last[21], yaw_end=yaw_end)
        kwargs = {}
        if press_limit is not None:
            kwargs['limit'] = press_limit
        if plateau is not None:
            kwargs['plateau'] = plateau
        teacher.press(**kwargs)
        teacher.put_back()
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        failure = str(exc)
    end = teacher.tick
    w = {k: np.asarray(v[start:end]) for k, v in c.trace.items()}
    commands = np.array([h[6] for h in c.controller.history[start:end]])
    if len(commands):
        np.testing.assert_allclose(commands[:, 14:31], np.broadcast_to(teacher.held, (len(commands), 17)),
                                   rtol=0., atol=1.e-12)
    with (dest/'world.npz').open('xb') as f:
        np.savez_compressed(f, **w, nominal=commands, end_qpos=c.data.qpos, end_qvel=c.data.qvel,
                            spill=c.powder.lost, final_surface=c.powder.surface())
    report = dict(autonomous=False, scope='teacher only', seed=cfg.seed, exact=start, samples=end-start,
                  stages=teacher.stages, failure=failure, diagnosis=evaluate(c, failure),
                  drives='unitree_rl_lab', teacher_ff=True, yaw_end=yaw_end)
    if len(commands):
        press = w['tool_forces'][:, 2, 2]
        report.update(lift_mm=float((w['qpos'][:, 62]-w['qpos'][0, 62]).max()*1000),
                      peak_N=float(press.max()), min_digit_N=float(w['grip_n'].min()),
                      unsupported_ms=int((w['base_n'] <= .5).sum()),
                      unsupported_press_ms=int(((w['base_n'] <= .5) & (press > .5)).sum()))
    c.controller.history = c.controller.history[start:end]
    c.controller.save(dest/'packets.npz')
    save(dest/'report.json', report)
    print(dest.name, 'failure=', failure, 'physical=', report['diagnosis'].get('physical'),
          'peak=', report.get('peak_N'), 'samples=', report['samples'], flush=True)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--source-dest', type=Path)
    p.add_argument('--yaw-end', type=float, default=65.)
    p.add_argument('--press-limit', type=float)
    p.add_argument('--plateau', type=float)
    a = p.parse_args()
    finish(a.folder, a.dest, a.source_dest, a.yaw_end, a.press_limit, a.plateau)
