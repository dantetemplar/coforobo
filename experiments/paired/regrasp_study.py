"""Frozen-camera stress task: detect a displaced grip and physically reopen, recenter and relift."""
import argparse
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicHermiteSpline

from mcp_flow.spatial_teacher import warp, tcp, TCP
from experiments.common.cell_teacher import save
from experiments.common.held_press import HeldCell
from experiments.paired.paired_scene import look, station, PREFIX
from experiments.paired.paired_lift import issue, score, trace
from experiments.tamping.press_data import STATE

BRANCH, PULSE, DURATION, DECIDE = 3400, 3420, 25, 3920  # stress plant and fixed action block boundaries
TRAIN = (0, 1, 2, 3, 5, 6, 8, 11)
TEST = (4, 9, 10, 14, 15, 7)


def history(cell, lag):
    """Previous packets only. No trace of the applied wrench or of the object."""
    records = cell.controller.history[-lag-399:len(cell.controller.history)-lag+1]
    if len(records) != 400:
        raise ValueError('Missing feedback')
    # Average 20 adjacent measurements per bin, retaining digit and taxel identity.
    raw = np.stack([np.r_[p.q[31:38], p.dq[31:38], p.tau[31:38], p.touch[0]]
                    for p, *_ in records])
    return raw.reshape(20, 20, 54).mean(1).astype('f')


def fork(parent):
    """Branch a complete integration state without resetting a joint or a controller filter."""
    m = parent.model
    child = HeldCell(parent.domain, m, deepcopy(parent.powder), parent.data.qpos)
    state = np.empty(mj.mj_stateSize(m, STATE))
    mj.mj_getState(m, parent.data, state, STATE)
    mj.mj_setState(m, child.data, state, STATE)
    child.prev = parent.prev.copy()
    for key in ('last_tau', 'last_acc', 'last_touch'):
        setattr(child.bus, key, getattr(parent.bus, key).copy())
    # Copy the controller state but not the complete immutable sample log.
    ctrl = parent.controller
    child.controller = deepcopy(ctrl, {id(ctrl.history): []})
    child.controller.fusion.read = lambda: child.controller.fusion.packet.touch
    return child


def correction(m, goals, action):
    if action == 0:
        return goals[DECIDE:]
    if action not in (-1, 1):
        raise ValueError('Unknown correction primitive')
    # Rotation and translation relative to the commanded wrist, not the true handle.
    d = mj.MjData(m)
    d.qpos[7:52] = goals[3200]
    mj.mj_kinematics(m, d)
    _, rotation = tcp(d, 'left', TCP['left'])
    along = -rotation[:, 2]
    across = np.cross([0., 0., 1.], along)
    translation = -.8*along + (15.5 if action == 1 else -.25)*across
    angle = 0. if action == 1 else -6.
    offset = np.r_[translation[:2], 0., 0., 0., angle]
    opened = goals[3200:DECIDE][::-1]
    rest = np.tile(goals[3200], (650, 1))
    nominal = np.vstack((rest, goals[3200:]))
    path = np.tile(m.qpos0, (len(nominal), 1))
    path[:, 7:52] = nominal
    # Keep the new centre constant after reaching the handle; no spline overshoot.
    smooth = CubicHermiteSpline([0., 649/(len(path)-1), 1.], [np.zeros(6), offset, offset], np.zeros((3, 6)))
    corrected = warp(m, path, 'left', smooth)
    return np.vstack((opened, corrected[:, 7:52]))


def contact(parent, goals, direction, magnitude):
    c = fork(parent)
    m = c.model
    initial = c.data.qpos[53:56].copy()
    arm = mj.MjData(m)
    arm.qpos[7:52] = goals[3200]
    mj.mj_kinematics(m, arm)
    axis = np.cross([0., 0., 1.], -tcp(arm, 'left', TCP['left'])[1][:, 2])
    force = magnitude*direction*axis
    for i in range(BRANCH, DECIDE):
        c.data.xfrc_applied[m.body('basket').id, :3] = force if PULSE <= i < PULSE+DURATION else 0.
        issue(c, goals[i:i+1])
    shift = float(1000*(c.data.qpos[53:56]-initial) @ axis)
    return c, shift, force


def run(root, folder, seed, route, actor=None):
    cfg = station(seed, route)
    folder.mkdir(exist_ok=False, parents=True)
    m, bed = cfg.build()
    start = look(m)
    parent = HeldCell(cfg, m, bed, start[0])
    goals = np.load(root/'bank.npz')['goals'][route]
    prefix = np.vstack((start[:, 7:52], goals[:BRANCH]))
    issue(parent, prefix)
    magnitude = float(np.random.default_rng([seed, route]).uniform(9.6, 10.1))
    reports = []
    packets = []
    for sign in (-1, 0, 1):
        c, shift, force = contact(parent, goals, sign, magnitude)
        observed = history(c, cfg.lag_ms)
        packets.append(observed)
        # Labels in training are inferred from the physical outcome on the mat,
        # not from a pulse flag, and never enter the student observation.
        label = int(np.sign(shift)) if abs(shift) > 5. else 0
        modes = {'teacher': label} if actor is None else actor(observed)
        if actor is not None:
            modes['unmodified'] = 0
        cache = {}
        for mode, choice in modes.items():
            if choice not in cache:
                child = fork(c)
                error = None
                try:
                    issue(child, correction(m, goals, choice))
                except (RuntimeError, ValueError, FloatingPointError) as exc:
                    error = str(exc)
                segments = [trace(node) for node in (parent, c, child)]
                combined = {k: np.concatenate([s[k] for s in segments if len(s[k])]) for k in segments[0]}
                result = score(combined, error)
                name = f'{sign}_{choice}.npz'
                with (folder/name).open('xb') as f:
                    np.savez_compressed(f, qpos=combined['qpos'], ctrl=combined['ctrl'], grip_n=combined['grip_n'],
                                        applied_N=force, schema=2,
                                        desired=np.asarray([h[6] for h in child.controller.history])[:len(child.trace['ctrl'])])
                cache[choice] = dict(file=name, **result)
            reports.append(dict(sign=sign, shift_mm=shift, mode=mode, label=label, choice=choice,
                                partial_N=c.trace['grip_n'][-1].tolist(), **cache[choice]))
            print(route, sign, round(shift, 2), mode, choice, cache[choice]['success'], cache[choice]['failure'], flush=True)
    with (folder/'input.npz').open('xb') as f:
        np.savez_compressed(f, features=packets)
    save(folder/'results.json', dict(seed=seed, route=route, force_N=magnitude, start_ms=PREFIX+PULSE,
                                     duration_ms=DURATION, decision_ms=PREFIX+DECIDE, rows=reports))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('folder', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('routes', type=int, nargs='+')
    p.add_argument('--actor', type=Path)
    args = p.parse_args()
    actor = None
    if args.actor:
        from experiments.paired.regrasp_policy import Actor
        actor = Actor(args.actor)
    for route in args.routes:
        run(args.root, args.folder/str(route), args.seed, route, actor)
