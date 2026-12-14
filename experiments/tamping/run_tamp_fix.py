"""One full native episode. Keep failures; never retry or edit a tool state."""
import argparse
from dataclasses import asdict
from pathlib import Path

import mujoco as mj
import numpy as np

from experiments.common.cell_teacher import save
from experiments.tamping.check_tamp_fix import assess
from experiments.common.held_press import HeldTamp, PLACE, VERSION as HELD
from experiments.common.palm_press import Tamp
from experiments.common.press_cell import Station, VERSION


def run(folder, seed, grip, press, clearance=True, release_holder=False, placement=PLACE):
    folder.mkdir(parents=True, exist_ok=False)
    t = (Tamp if release_holder else HeldTamp)(Station.draw(seed))
    failure = None
    try:
        if release_holder:
            t.prepare()
        else:
            t.prepare(placement)
        if clearance and release_holder:
            # Privileged teacher: measure the actual post-release direction, not the reset yaw.
            along = t.cell.data.body('basket').xmat.reshape(3, 3) @ [1., 1., 0.]
            yaw = np.degrees(np.arctan2(along[1], along[0]))
            grip = list(grip)
            grip[5] = float(min(grip[5], yaw-22.5))
        t.pickup(*grip)
        t.press(*press)
        t.put_back()
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        failure = str(exc)
    return record(t, folder, failure, grip, press, clearance, release_holder, placement)


def record(t, folder, failure, grip, press, clearance, release_holder, placement, *, operator=None):
    c, b = t.cell, t.bed
    info = dict(domain=asdict(c.domain), environment=VERSION, mujoco=mj.__version__, failure=failure,
                teacher='privileged IK and force/settlement feedback', grip=grip, press=press, clearance=clearance,
                return_tick=c.return_tick, stages=t.stages, bulk=b.bulk, distribution=t.spread)
    if not release_holder:
        info.update(holder_mode=HELD, placement=placement, heel_target_N=c.support_n, clearance=False)
    if operator is not None:
        info['operator'] = operator
    save(folder/'initial.json', info)
    w = {k: np.asarray(v[:t.tick]) for k, v in c.trace.items() if v}
    w.update(fields=np.asarray(c.fields), end_qpos=c.data.qpos, end_qvel=c.data.qvel, spill=b.lost,
             final_surface=b.surface(), density=b.density, initial_height=b.initial, loose=b.h)
    with (folder/'world.npz').open('xb') as f:
        np.savez_compressed(f, **w)
    c.controller.save(folder/'telemetry.npz')
    report = assess(w, info)
    save(folder/'result.json', report)
    print(report)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('seed', type=int)
    p.add_argument('--grip', type=float, nargs=7)
    p.add_argument('--release-holder', action='store_true', help='Legacy diagnostic: let go after seating')
    p.add_argument('--placement', nargs=5, type=float, default=PLACE,
                   metavar=('X_M', 'Y_M', 'YAW_DEG', 'SINK_M', 'HEEL_LEAD_M'))
    p.add_argument('--press', type=float, nargs=6, default=[90., .025, .09, .005, .35, .024])
    p.add_argument('--fixed-yaw', action='store_false', dest='clearance', help='Original diagnostic only')
    args = p.parse_args()
    if args.grip is None:
        args.grip = [36.5, .012, 1.465, 1.432, 16., 25. if args.release_holder else 55., .115]
    report = run(**vars(args))
    raise SystemExit(0 if report['success'] else 1)
