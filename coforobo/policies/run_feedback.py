"""Paired physical validation of single-scan BC, direct tracking and residual PPO."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json

import mujoco as mj
import numpy as np

from coforobo.perception.eye_feedback import Feedback
from coforobo.world.grind import CycleError
from coforobo.perception.head_camera import preview
from coforobo.policies.motor_policy import MotorPolicy
from coforobo.world.pickup import SCENE
from coforobo.world.pickup_bc import place, scenes
from coforobo.world.robot import OUT
from coforobo.policies.run_policy import rollout
from coforobo.perception.stereo_model import CENTER, SCALE, StereoNet

MODES = ('frozen', 'direct', 'ppo')


def cases(count, seed):
    rng = np.random.default_rng(seed)
    for i, scene in enumerate(scenes(count, seed)):
        start = int(rng.integers(1340, 2480))
        angle = rng.uniform(-np.pi, np.pi)
        axis = np.array([np.cos(angle), np.sin(angle)])
        force = rng.uniform(7.5, 9.5) if i % 3 != 2 else 0.
        # Sample near the middle of the mat so that a push in either
        # direction remains within the original grasp workspace.
        scene[:2] = CENTER[:2] + .42*(scene[:2]-CENTER[:2]) - .004*axis
        for mode in MODES:
            yield i, scene, [start, *(force*axis)], mode, False


def trial(job):
    i, scene, push, mode, save = job
    model = mj.MjModel.from_xml_path(str(SCENE))
    place(model, scene[:3])
    model.body('grinder').pos[:2] += scene[3:]
    motor = MotorPolicy(OUT / 'policy/motor_bc.npz')
    net = StereoNet(OUT / 'vision/stereo_net.npz')
    feedback = None if mode == 'frozen' else Feedback(OUT / 'feedback/feedback.npz', direct=mode == 'direct',
                                                      gated=mode == 'gated')
    result = dict(case=i, mode=mode, scene=scene.tolist(), push=push)
    try:
        cycle, pair, estimate, progress = rollout(model, motor, net, feedback=feedback, push=push)
    except (ValueError, CycleError) as error:
        return dict(**result, failure=str(error))
    log = {k: np.asarray(v) for k, v in cycle.trace.items()}
    target = CENTER + feedback.target * SCALE if feedback else estimate
    # Post-push position before H2 makes any contact. Evaluation only.
    xy = log['basket_xyz'][3700, :2]
    if save:
        times, observed, corrected, crops = map(np.stack, zip(*feedback.log))
        np.savez_compressed(OUT / 'feedback/feedback_run.npz', **log, dt=cycle.dt, controller='feedback',
                            estimate=estimate, truth=scene, views=[preview(pair, estimate[:3])],
                            rgb=pair.rgb, progress=progress, grinder_xy=scene[3:], push=push,
                            tracking_ms=times, measurements=CENTER[:2]+observed*SCALE[:2], mode=mode,
                            predictions=CENTER+corrected*SCALE, crops=crops)
    return dict(**result, shift_mm=float(np.linalg.norm(xy-scene[:2])*1000),
                initial_error_mm=float(np.linalg.norm(xy-estimate[:2])*1000),
                corrected_error_mm=float(np.linalg.norm(xy-target[:2])*1000),
                frames=len(feedback.log) if feedback else 1, active=bool(feedback and feedback.active),
                lift_mm=float((log['basket_xyz'][-1, 2]-cycle.floor_z)*1000),
                dose=cycle.dose, peak_fork_n=float(log['fork_n'].max()),
                travel_mm=float(log['travel'].max()*1000),
                hold_spread_mm=float(np.ptp(log['basket_xyz'][-1500:], axis=0).max()*1000))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', type=int)
    parser.add_argument('--gated', action='store_true', help='Apply corrections only after detected motion')
    parser.add_argument('--seed', type=int, default=5927)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--push', type=float, nargs=3, default=[1570, -6.3, 6.3], metavar=('MS', 'FX', 'FY'))
    parser.add_argument('--scene', type=float, nargs=5, default=[.384, .045, 48, .004, -.003])
    args = parser.parse_args()
    if args.test is None:
        if not 1200 < args.push[0] < 3200 or not float(args.push[0]).is_integer():
            parser.error('Choose an integer disturbance time between 1200 and 3200 ms')
        result = trial((0, np.array(args.scene), args.push, 'gated' if args.gated else 'ppo', True))
        print(json.dumps(result, indent=2))
        if 'failure' in result:
            raise SystemExit(1)
        return
    if args.test < 1 or args.workers < 1:
        parser.error('Test count and workers must be positive')
    results = []
    jobs = cases(args.test, args.seed)
    if args.gated:
        jobs = ((i, scene, push, 'gated', save) for i, scene, push, mode, save in jobs if mode == 'ppo')
    with ProcessPoolExecutor(args.workers) as pool:
        for result in pool.map(trial, jobs):
            print(result['case'], result['mode'], result.get('failure', 'pass'), flush=True)
            results.append(result)
    prefix = 'feedback_gated' if args.gated else 'feedback_test'
    (OUT / 'feedback' / f'{prefix}_{args.seed}.json').write_text(json.dumps(results, indent=2))
    for mode in (('gated',) if args.gated else MODES):
        group = [r for r in results if r['mode'] == mode]
        passed = sum('failure' not in r for r in group)
        print(mode, passed, '/', len(group))
    if any('failure' in r for r in results if r['mode'] in ('ppo', 'gated')):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
