"""Regenerate a prefix episode under official drives with a small left-index closure fix."""
import argparse
import json
from pathlib import Path

import numpy as np
from coforobo_h2 import drives

from coforobo.audit.bare_prefix import evaluate
from coforobo.env.bare import BareCell, BareStation
from coforobo.policy.pickup_bc import park
from coforobo.util import load, save


def smooth(x):
    z = np.clip(x, 0., 1.)
    return z*z*(3.-2.*z)


def fix(folder, dest, delta=-.02, start_ms=7000, end_ms=8000):
    folder, dest = Path(folder), Path(dest)
    info = load(folder/'initial.json')
    cfg = BareStation.from_record(info['domain'])
    dest.mkdir(exist_ok=False, parents=True)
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
    ramp = smooth((np.arange(len(nominal))-start_ms)/(end_ms-start_ms))
    nominal[:, 30] += delta*ramp
    lo, hi = m.actuator_ctrlrange.T
    goal = initial.copy()
    for i, cmd in enumerate(nominal):
        if ((cmd < lo-1e-7) | (cmd > hi+1e-7)).any():
            raise ValueError(('outside limit', i))
        goal[c.pos] = cmd
        if error := c.step(goal):
            raise RuntimeError((i, error))
    n = len(c.trace['ctrl'])
    world = {k: np.asarray(v[:n]) for k, v in c.trace.items()}
    fields = np.asarray(c.fields)
    surface = c.powder.surface()
    result = evaluate(dict(world, fields=fields, spill=c.powder.lost, final_surface=surface),
                      cfg, None, c.return_tick)
    if not result['through_return'] or not result['grinding']['task_success']:
        raise RuntimeError(result)
    q = world['qpos']
    result.update(seed=cfg.seed, picked=bool(c.picked), dose=float(c.dose),
                  max_lift_mm=float((q[:, 55]-c.floor_z).max()*1000),
                  three_digit_ms=int((world['grip_n'].min(1) > .5).sum()),
                  drives='unitree_rl_lab', teacher_ff=True,
                  correction=dict(joint='left_hand_index_1', delta_rad=delta,
                                  ramp_ms=[start_ms, end_ms]))
    out_info = json.loads(json.dumps(info))
    out_info.update(drives='unitree_rl_lab', teacher_ff=True, correction=result['correction'])
    with (dest/'world.npz').open('xb') as f:
        np.savez_compressed(f, **world, fields=fields, spill=c.powder.lost,
                            final_surface=surface, nominal=nominal[:n],
                            end_qpos=c.data.qpos, end_qvel=c.data.qvel)
    c.controller.save(dest/'packets.npz')
    save(dest/'initial.json', out_info)
    save(dest/'result.json', result)
    print(dest.name, result['through_return'], result['grinding']['task_success'],
          result['samples'], result['return_tick'], flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('dest', type=Path)
    p.add_argument('--delta', type=float, default=-.02)
    a = p.parse_args()
    fix(a.folder, a.dest, a.delta)
