"""Regenerate a supported turn episode (default: seed 17875000) from privileged labels."""
import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np
from coforobo_h2 import drives
from scipy.interpolate import CubicSpline

from coforobo.control.arms import Arms
from coforobo.env.bare import VERSION, BareCell, BareStation
from coforobo.env.press_cell import Station
from coforobo.policy.pickup_bc import park
from coforobo.scene.tool_geometry import load as load_profiles
from coforobo.teacher.bare_labels import Chain, clearance, relabel
from coforobo.teacher.bare_landing import filter_turn, plan
from coforobo.teacher.bare_seating import shifted
from coforobo.teacher.bare_turn import evaluate
from coforobo.teacher.core import PROFILES, distribute
from coforobo.teacher.tamp_teacher import grind_paths
from coforobo.util import save


def build_labels(seed, relief_mm):
    cfg = Station.draw(seed)
    model, _ = cfg.build()
    grip = load_profiles(PROFILES)
    chunks = []
    for name, block in grind_paths(model, grip['left']):
        chunks.append(block)
        if name == 'withdraw':
            break
    full = np.concatenate(chunks, axis=0)
    pos = model.jnt_qposadr[model.actuator_trnid[:, 0]]
    goals = full[::10][:, pos].astype(float)
    arms = Arms().model
    chain = Chain(arms)
    left, mm, deg = relabel(chain, goals[None], incline=9.18, yaw=2.0, raise_mm=4.05)
    right_chain = Chain(arms, 'right')
    right, err, angle = clearance(right_chain, goals[None], 9.0, 5.0)
    if max(mm.max(), deg.max(), err.max(), angle.max()) > .05:
        raise ValueError('Retarget error')
    knots = goals.copy()
    knots[:, 17:24] = left[0]
    knots[:, 31:38] = right[0]
    knots = shifted(chain, knots, relief_mm)
    return knots


def generate(dest, seed=17875000, relief_mm=1.3, lean=.115, sink_mm=.25, sigma=32.):
    dest = Path(dest)
    dest.mkdir(exist_ok=False, parents=True)
    cfg = BareStation.draw(seed)
    m, bed = cfg.build()
    legacy_kp = m.actuator_gainprm[:, 0].copy()
    legacy_kd = -m.actuator_biasprm[:, 2].copy()
    drives.apply(m)
    initial = park(m)
    initial[m.joint('head_pitch_joint').qposadr.item()] = .82
    c = BareCell(cfg, m, bed, initial)
    drives.sync_servo(m, c.controller.servo)
    c.controller.servo.enable_teacher_feedforward(legacy_kp, legacy_kd)
    lo, hi = m.actuator_ctrlrange.T
    knots = build_labels(seed, relief_mm)
    path = CubicSpline(np.arange(2820)*10., knots)(np.arange(28200).clip(max=28190)).clip(lo, hi)
    goal = initial.copy()
    nominal = []
    for _ in range(cfg.rgb_lag_ms):
        nominal.append(initial[c.pos].copy())
        if error := c.step(goal):
            raise RuntimeError(('prefix-prelude', error))
    for i, cmd in enumerate(path):
        goal[c.pos] = cmd
        nominal.append(cmd.copy())
        if error := c.step(goal):
            raise RuntimeError(('prefix', i, error))
    if not c.return_tick or c.dose != 1.:
        raise RuntimeError('Missing loaded return')
    print('prefix', len(c.trace['ctrl']), 'return', c.return_tick, flush=True)
    start = len(c.trace['ctrl'])
    stages = {}

    def last():
        q = m.qpos0.copy()
        q[c.pos] = c.prev
        return q

    def drive(name, commands):
        stages[name] = len(c.trace['ctrl'])-start
        for q in commands:
            if not np.isfinite(q).all() or (q[c.pos] < lo-1e-7).any() or (q[c.pos] > hi+1e-7).any():
                raise ValueError('Outside actuator limits: '+name)
            nominal.append(q[c.pos].copy())
            if error := c.step(q):
                raise RuntimeError((name, error))

    drive('distribution', distribute(m, last(), 1.65, 1.))
    for name, z, count, ms in [('turn', 1.19, 64, 2450), ('lower', 1.075, 46, 1850),
                               ('land', c.level_z-.001*sink_mm, 22, 1250)]:
        poses = plan(m, last(), c.data.qpos.copy(), np.array([.415, .05, z]), -10., lean, count, ms)
        if name == 'turn' and sigma:
            poses = filter_turn(poses, sigma)
        drive(name, poses)
        if name == 'lower':
            drive('settle', np.tile(last(), (350, 1)))
    # bare_turn requires 36300 + rgb_lag_ms; standard continuation is 8050,
    # so keep an extra 50 ms of the landed support hold.
    drive('hold', np.tile(last(), (800, 1)))
    n = len(c.trace['ctrl'])
    expected = 36300+cfg.rgb_lag_ms
    if n != expected:
        raise RuntimeError(f'Length {n} != {expected}')
    world = {k: np.asarray(v[:n]) for k, v in c.trace.items()}
    fields = np.asarray(c.fields)
    surface = c.powder.surface()
    result = evaluate(dict(world, fields=fields, spill=c.powder.lost, final_surface=surface),
                      cfg, None, c.return_tick)
    if not result['landed']:
        raise RuntimeError(result)
    q = world['qpos']
    result.update(seed=seed, picked=bool(c.picked), dose=float(c.dose),
                  max_lift_mm=float((q[:, 55]-c.floor_z).max()*1000),
                  three_digit_ms=int((world['grip_n'].min(1) > .5).sum()),
                  drives='unitree_rl_lab', teacher_ff=True)
    info = dict(scope='heel-free-turn', tool=VERSION, domain=asdict(cfg),
                mujoco=mj.__version__, drives='unitree_rl_lab', teacher_ff=True,
                recipe='privileged bare prefix labels + supported landing; redo probe',
                labels={'seed': seed, 'relief_mm': relief_mm, 'sigma': sigma})
    # asdict contains numpy scalar tuples; normalise through JSON.
    import json
    info['domain'] = json.loads(json.dumps(info['domain']))
    with (dest/'world.npz').open('xb') as f:
        np.savez_compressed(f, **{k: np.asarray(v[:n]) for k, v in c.trace.items()},
                            fields=fields, spill=c.powder.lost, final_surface=surface,
                            nominal=np.asarray(nominal[:n]), end_qpos=c.data.qpos,
                            end_qvel=c.data.qvel)
    c.controller.save(dest/'packets.npz')
    save(dest/'initial.json', info)
    save(dest/'result.json', result)
    print(result, flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest', type=Path)
    p.add_argument('--seed', type=int, default=17875000)
    p.add_argument('--relief-mm', type=float, default=1.3)
    p.add_argument('--sigma', type=float, default=32.)
    a = p.parse_args()
    generate(a.dest, a.seed, a.relief_mm, sigma=a.sigma)
