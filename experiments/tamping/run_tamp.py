"""Run one recorded native H2 pickup, grinding and tamping demonstration with an IK teacher."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import secrets

import mujoco as mj
import numpy as np

from coforobo.world.grind import CycleError
from experiments.common.controller import Controller
from experiments.common.demo import reset_scene
from experiments.common.policy import OUT
from experiments.common.powder import Batch, Powder, VERSION as PUCK
from experiments.common.press_motion import Stroke
from experiments.tamping.press_net import Release, PERIOD
from experiments.common.tamp_scene import TampCycle, assets, scene
from experiments.common.tamp_teacher import grind_paths, supported, tamp_paths


def run(folder, seed, *, release=None, fixed=False, batch_seed=None, flat=False, speed=11., support=True,
        profiles=None, refined=False):
    if release is not None and fixed:
        raise ValueError('Choose a single policy')
    deeper = release is not None or fixed
    batch_seed = seed if batch_seed is None else batch_seed
    powder = Powder(Batch.sample(batch_seed, flat=flat)) if deeper else None
    policy = Release(release) if release is not None else None
    folder.mkdir(parents=True, exist_ok=False)
    pose = reset_scene(seed)
    from experiments.common.tool_geometry import VERSION as PROFILE, load
    refined = refined or profiles is not None
    grips = load(profiles) if profiles is not None else {}
    model = scene(pose, powder=powder, refined=refined)
    paths = grind_paths(model, grips.get('left'))
    name, first = next(paths)
    cycle = TampCycle(model, first[0], Controller(), powder=powder)
    meta = dict(**assets(), seed=seed, scene=pose.tolist(), mujoco=mj.__version__,
                controller='IK teacher + H2 sensor servo', privileged=True)
    if refined:
        meta.update(contact_geometry=PROFILE, grip_actions={k: v.tolist() for k, v in grips.items()})
    if deeper:
        meta.update(environment=PUCK, batch=asdict(powder.batch), batch_seed=batch_seed, speed_mm_s=speed, support=support,
                    release='learned' if policy else 'fixed_14mm',
                    release_sha256=hashlib.sha256(release.read_bytes()).hexdigest() if policy else None)
    with (folder/'initial.json').open('x') as out:
        json.dump(meta, out, indent=2)
    stages, decisions = {}, []

    def execute(key, goals):
        stages[key] = len(cycle.trace['ctrl'])
        positions = goals[:, cycle.pos]
        if not np.isfinite(positions).all() or abs(positions[0]-cycle.prev).max() > .025:
            raise CycleError('Discontinuous command')
        for goal in goals:
            problem = cycle.step(goal)
            if problem:
                raise CycleError(problem)
        print(key, len(cycle.trace['ctrl']), 'dose', cycle.dose, 'compression mm',
              round(float(1000*np.mean(cycle.compression)), 3), flush=True)
        return goals[-1]

    def press(block):
        stroke = Stroke(block, speed)
        stages['press'] = len(cycle.trace['ctrl'])
        for i, goal in enumerate(stroke.down):
            if policy is not None:
                # Same latched samples as the servo, before the integration being requested.
                scores = policy.observe(cycle.bus.last_tau, cycle.bus.last_touch)
                stop = False
                if i % PERIOD == 0:
                    decisions.append(scores)
                    stop = bool(scores.argmax())
            else:
                stop = stroke.distance[i] >= 14.
            problem = cycle.step(goal)
            if problem:
                raise CycleError(problem)
            if stop:
                brake, withdraw = stroke.release(i+1)
                execute('brake', brake)
                execute('unload', withdraw)
                return
        raise CycleError('No release within travel budget')

    failure = None
    try:
        last = execute(name, first)
        for key, block in paths:
            if key == 'lower' and not cycle.returned:
                raise CycleError('No stable loaded return')
            last = execute(key, block)
        # Privileged teacher only: the live target comes from the resting basket, not a sensor claim.
        blocks = tamp_paths(model, last, cycle.data, deeper=deeper, right=grips.get('right'))
        if deeper and support:
            blocks = supported(model, cycle.data, blocks)
        for key, block in blocks:
            if key == 'stroke':
                press(block)
            else:
                execute(key, block)
    except (ValueError, RuntimeError, FloatingPointError) as error:
        failure = str(error)
    log = {k: np.asarray(v[:len(cycle.trace['ctrl'])]) for k, v in cycle.trace.items()}
    log.update(truth=pose, dt=cycle.dt, interrupted=failure is not None, end_qpos=cycle.data.qpos.copy())
    if deeper:
        log.update(release_logits=np.asarray(decisions).reshape(-1, 2), initial_height=powder.initial)
    with (folder/'world.npz').open('xb') as f:
        np.savez_compressed(f, **log)
    cycle.controller.save(folder/'telemetry.npz')
    from experiments.tamping.tamp_score import assess
    report = assess(log, failure, batch=powder.batch if deeper else None)
    with (folder/'result.json').open('x') as out:
        json.dump(dict(**meta, stages_ms=stages, **report), out, indent=2, allow_nan=False)
    print(report)
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', type=int)
    p.add_argument('--profiles', type=Path, help='Learned left and right grasps with profile hulls')
    p.add_argument('--refined', action='store_true', help='Profile geometry only, for legacy-action diagnostic')
    p.add_argument('--output', type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--release', type=Path, help='Learned release weights (puck-3)')
    mode.add_argument('--fixed', action='store_true', help='Same puck and path, fixed brake point at 14 mm')
    p.add_argument('--batch-seed', type=int)
    p.add_argument('--flat', action='store_true')
    p.add_argument('--no-support-correction', action='store_true', help='Reproduce the original heel diagnostic')
    p.add_argument('--speed', type=float, default=11., help='Approach rate in mm/s')
    args = p.parse_args()
    if not (args.release or args.fixed) and (args.flat or args.batch_seed is not None or args.speed != 11.):
        p.error('Choose --release or --fixed for powder options')
    seed = args.seed if args.seed is not None else secrets.randbelow(2**30)
    variant = 'learned' if args.release else 'fixed' if args.fixed else 'teacher'
    result = run(args.output or OUT/'tamping'/f'{variant}_{seed}', seed, release=args.release, fixed=args.fixed,
                 batch_seed=args.batch_seed, flat=args.flat, speed=args.speed, support=not args.no_support_correction,
                 profiles=args.profiles, refined=args.refined)
    raise SystemExit(0 if result['task_success'] else 1)
